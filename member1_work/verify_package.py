"""Verify archived files, run perception state tests and optional CPU model tests."""
from pathlib import Path
import argparse, hashlib, json
ROOT=Path(__file__).resolve().parent

def verify(models=False):
    manifest=json.loads((ROOT/"manifest.json").read_text())
    for file, digest in manifest["sha256"].items():
        assert hashlib.sha256((ROOT/file).read_bytes()).hexdigest()==digest, file
    from member1 import Member1Agent
    from member1.perception.perception_agent import smoke_test
    from member1.agent import validate_weight
    smoke_test()
    events=[json.loads(line) for line in (ROOT/"artifacts/perception/emergency_events.jsonl").read_text().splitlines()]
    assert len(events)==1 and not events[0]["priority_authorized"]
    observations=[json.loads(line) for line in (ROOT/"artifacts/perception/observations.jsonl").read_text().splitlines()]
    assert len(observations)==599 and all(not x["priority_authorized"] for x in observations)
    print("PASS: manifest, perception lifecycle, recorded demo")
    weights=ROOT/"checkpoints/best.pt"
    if weights.exists():
        validate_weight(weights,json.loads((ROOT/"artifacts/perception/model_reference.json").read_text()))
        print("PASS: YOLO checkpoint hash (no inference performed)")
    else:
        print("MISSING: live perception checkpoint best.pt; attach separately")
    if models and not all((ROOT/"artifacts/prediction/pems04"/f).exists() for f in ("metadata.json","graph_pairs.npy","lstm_weights.pt","stgnn_weights.pt")):
        print("MISSING: private prediction artifacts. Restore them before model smoke testing.")
        models=False
    if models:
        import numpy as np
        import torch
        torch.set_num_threads(2)
        from member1.prediction.predictor_api import CongestionPredictor
        base=ROOT/"artifacts/prediction/pems04"
        for name in ("persistence","lstm","stgnn"):
            predictor=CongestionPredictor(base,name)
            m=predictor.meta
            # Artificial inputs only to test the interface; NOT accuracy metrics.
            history=np.broadcast_to(np.array(m["mean"],dtype=np.float32),(3,len(m["node_ids"]),len(m["feature_names"]))).copy()
            result=predictor.predict(history,m["node_ids"],m["feature_names"],300)
            assert result["cold_start"] and np.array(result["forecast"]).shape==(2,307,2)
            assert np.isfinite(result["forecast"]).all()
        agent=Member1Agent()
        result=agent.predict_public(history,[0,300,600],m["node_ids"],m["feature_names"])
        assert result["forecast_times_sec"]==[1500,2100] and not result["routing_eligible"]
        try:
            agent.predict_public(history,[0,30,600],m["node_ids"],m["feature_names"])
        except ValueError: pass
        else: raise AssertionError("Irregular timestamps accepted.")
        try:
            agent.predict_sumo(history,[0,60,120],m["node_ids"],m["feature_names"])
        except RuntimeError as exc: assert "pending" in str(exc)
        else: raise AssertionError("Missing SUMO model accepted.")
        print("PASS: 3 CPU models, single facade, cold start, timestamp guard, SUMO guard")
    print("PACKAGE VERIFIED: prototype; not final city integration.")

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--models",action="store_true")
    verify(p.parse_args().models)
