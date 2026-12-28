# Public source handoff

This public-source export deliberately excludes raw datasets, videos, research archives and model weights/graph metadata pending publication-rights verification. Share the original full private handoff with teammates and attach the exact YOLO checkpoint from Drive. Run `python verify_package.py` for source/lifecycle checks. The model smoke test requires the private PeMS04 artifact directory. No final Hyderabad model exists yet.

# TrafficMesh — Member 1 combined prototype handoff

**One package, two reusable modules.** Perception is Agent 1; congestion prediction is Member 1's part of Agent 2 (Traffic & Route Optimization). The project's four-agent architecture remains unchanged. This is a standalone prototype handoff, not a live multi-agent integration.

## Quick start
1. Extract the package into its own folder (e.g. TrafficMesh_Member1).
2. From that folder: install dependencies with `python -m pip install -r requirements.txt`.
   If you only need prediction, use requirements-prediction.txt. For lifecycle replay alone, no model libraries are needed.
3. Run `python verify_package.py --models` (without --models for archive and lifecycle checks only).
4. Attach the EXACT verified YOLO checkpoint using attach_yolo_weights.py or copy it into checkpoints/best.pt. This passed the prior Colab integrity check, but its bytes were not in the two uploaded ZIPs.
5. Put this folder on your team project's Python path. Use `from member1 import Member1Agent`.

## What to send to teammates

The final single ZIP after attaching YOLO best.pt. Do not retrain the public models. Forecast weights and metadata are included. The actual live demo annotated video and original raw image archives are not in the supplied handoff; the recorded observation/event logs are included. The optional SUMO model will be added after training on the full team logs. In the meantime the public forecast is a demonstration, not a Hyderabad forecast.

### Perception interface (one Agent instance per camera/session)

```python
from member1 import Member1Agent
from member1.perception import PerceptionConfig

agent = Member1Agent(device="cpu")
agent.open_perception(PerceptionConfig(camera_id="camera_01"))
# In your sequential OpenCV frame loop:
annotated, observation = agent.perceive_frame(frame, frame_index, timestamp_sec)
# Send observation["emergency_alerts"] and observation["candidate_lifecycle_events"].
# At end of stream:
closure_events = agent.close_perception()
```

Use fresh session IDs, strictly increasing frame indices/video seconds, camera-local tracking. The default ROI and intersection labels are demo-only; set genuine road/lane/intersection IDs and a calibrated ROI before mapping. Candidate confidence and persistence alone never authorize emergency priority. Do not forward archived demo alerts as live traffic; coordinator needs verification, deduplication and receiver-side freshness/timeout, independent of relative video timestamps. Count proxy is not vehicles/km. Do not use source-video frame timestamps as simulation clock unless explicitly aligned.

### Prediction interface

```python
from member1 import Member1Agent
import json
from pathlib import Path

agent = Member1Agent(device="cpu")
meta = json.loads(Path("artifacts/prediction/pems04/metadata.json").read_text())
# history = numeric ndarray [T, 307, 3], correct sensor and feature order.
# timestamps = T regularly spaced episode-relative seconds, every 300 seconds.
result = agent.predict_public(history, timestamps, meta["node_ids"], meta["feature_names"])
# result["forecast"] -> [horizon, road, target], horizons 900 and 1500 seconds.
# result["routing_eligible"] is False: PeMS04 demo only.
```

The facade validates time spacing and rejects mismatched feature/node order. Short history is padded with earliest observed step and flagged cold_start. Do not feed camera visible counts directly into PeMS04/SUMO forecasts: the features and road mappings differ. Caller must ensure a single run, aligned road IDs, and fresh timestamps. Prediction never authorizes emergency priority.

### Team integration (pending)

Member 2 must provide actual detector_timeseries.csv, road_adjacency.csv, episodes.csv, congestion_summary.csv. Train separate SUMO weights in 04 notebook, align independent episode splits and confirm units. After a successful run, place the full `sumo/` model directory under artifacts/prediction/ and copy the matching run status.json as artifacts/prediction/sumo_status.json. The facade gates team forecasts until this is present and declares confirmed training (not just a smoke run). Team forecast expects 60-second intervals and features vehicle_count, queue_length, mean_speed, occupancy with 3/5 minute horizons; outputs speed, queue length. The routing agent chooses cost rules, checks timestamp freshness, and maps road IDs; coordinator verifies emergency requests; signal controller owns safe signal transitions. Never use public weights for the city graph.

## Evidence and limitations

- Perception prototype: 599-frame ambulance clip, one candidate alert, no duplicate, CPU processing ~6.37 FPS; independent A2 target NOT passed. Provisional validation precision 92.86%, recall 72.22%, F1 81.25% (18 positive ground-truth objects). Counting/tracking calibration, physical density and final test pending. True FPR and count RMSE not measured.
- Public PeMS04: 307 sensors, 845 sampled held-out test windows. ST-GNN MAE 23.121/25.586 (flow) and 1.594/1.926 (speed) at 15/25 min; lowest reported MAE/RMSE among comparators. Reproduced independently. CPU P95 2.61 ms on original run; does not guarantee city latency. Single training seed.
- Hyderabad SUMO traffic files were samples only (12 steps). No complete windows, no city checkpoint. No integrated system evaluation yet.

## Layout

- member1/agent.py: one facade for the two modules.
- member1/perception/: verified YOLO/ByteTrack source.
- member1/prediction/: verified preprocessing, models, training, prediction API source.
- artifacts/perception/: configuration, model reference, observed counts, lifecycle/alert logs, noise report.
- artifacts/prediction/: result tables, plots, CPU benchmark, PeMS04 state_dict checkpoints and normalization/graph metadata.
- checkpoints/: reserved for actual YOLO best.pt.
- notebooks/: active training and demonstration workflow. Old exploratory variants are deliberately excluded.
- research/: archived Stage A1 audit package, earlier normal-traffic evidence and source dataset sample CSVs.
- verify_package.py: manifest, lifecycle, optional CPU smoke checks.
- attach_yolo_weights.py: hash-checked creation of a single ZIP including YOLO weights.
