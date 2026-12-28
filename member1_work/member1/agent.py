"""Single integration entry point; perception and prediction stay independent."""
from pathlib import Path
import json
import hashlib
import math

ROOT = Path(__file__).resolve().parents[1]

def json_file(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))

def validate_weight(weights, reference):
    path = Path(weights)
    if not path.is_file():
        raise FileNotFoundError("Missing YOLO best.pt. Attach the exact checkpoint from Drive.")
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    if h.hexdigest() != reference["sha256"]:
        raise ValueError("YOLO checkpoint SHA-256 does not match the verified model.")
    return path

class Member1Agent:
    """One perception session per instance. Public prediction is DEMO only."""
    def __init__(self, root=None, device="cpu"):
        self.root = Path(root) if root is not None else ROOT
        self.device = device
        self._perception = None
        self._public = None
        self._sumo = None

    def open_perception(self, config=None, weights=None):
        from .perception import PerceptionAgent, PerceptionConfig
        if self._perception is not None:
            raise RuntimeError("Close the current camera session first.")
        reference = json_file(self.root / "artifacts/perception/model_reference.json")
        path = validate_weight(weights or self.root / "checkpoints/best.pt", reference)
        # Do not reuse the archived session ID; every new camera session gets a new ID.
        self._perception = PerceptionAgent(path, config or PerceptionConfig(), self.device)
        return self._perception

    def perceive_frame(self, frame, frame_index, timestamp_sec):
        if self._perception is None:
            raise RuntimeError("Call open_perception() first.")
        return self._perception.process_frame(frame, frame_index, timestamp_sec)

    def close_perception(self):
        if self._perception is None:
            return []
        events = self._perception.close()
        self._perception = None
        return events

    @staticmethod
    def _forecast(predictor, history, timestamps, node_ids, feature_names):
        # All timestamps must be seconds from the same run, strictly chronological.
        # The caller must obtain history from the associated dataset/simulation.
        times = [float(t) for t in timestamps]
        if len(times) != len(history) or not times or not all(math.isfinite(t) and t >= 0 for t in times):
            raise ValueError("One finite nonnegative timestamp is required per history step.")
        interval = predictor.meta["step_seconds"]
        if any(not math.isclose(b-a, interval, rel_tol=0, abs_tol=1e-6)
               for a,b in zip(times, times[1:])):
            raise ValueError("History must have the exact sampling interval, without gaps.")
        message = predictor.predict(history, node_ids, feature_names, interval)
        return {**message, "forecast_origin_sec": times[-1],
                "forecast_times_sec": [times[-1]+h for h in message["horizon_seconds"]],
                "time_base": "caller_episode_relative_seconds"}

    def predict_public(self, history, timestamps, node_ids, feature_names):
        """PeMS04 benchmark demonstration only: 307 sensors, 15/25 minute horizons."""
        from .prediction.predictor_api import CongestionPredictor
        if self._public is None:
            self._public = CongestionPredictor(self.root / "artifacts/prediction/pems04", device=self.device)
        result = self._forecast(self._public, history, timestamps, node_ids, feature_names)
        return {**result, "routing_eligible": False, "usage": "PUBLIC_BENCHMARK_ONLY"}

    def predict_sumo(self, history, timestamps, node_ids, feature_names):
        """Separate team model; refuses public weights or missing/unconfirmed SUMO data."""
        from .prediction.predictor_api import CongestionPredictor
        base = self.root / "artifacts/prediction"
        status_path = base / "sumo_status.json"
        if not status_path.is_file():
            raise RuntimeError("Hyderabad SUMO model pending. Train and supply the separate SUMO bundle first.")
        status = json_file(status_path)
        if status.get("sumo") != "trained_units_confirmed" or status.get("quick_test") is not False:
            raise RuntimeError("SUMO training/measurement units not confirmed.")
        if self._sumo is None:
            meta = json_file(base / "sumo/metadata.json")
            if (meta.get("dataset") != "team_sumo" or meta.get("step_seconds") != 60
                    or meta.get("feature_names") != ["vehicle_count","queue_length","mean_speed","occupancy"]
                    or meta.get("horizons_steps") != [3,5] or meta.get("quick_test_only") is not False):
                raise ValueError("Wrong model/configuration for team SUMO prediction.")
            self._sumo = CongestionPredictor(base / "sumo", device=self.device)
        result = self._forecast(self._sumo, history, timestamps, node_ids, feature_names)
        # Caller still owns road mapping, stale-data checks, routing policy and verification.
        return {**result, "usage": "TEAM_SIMULATION_FORECAST", "priority_authorized": False}
