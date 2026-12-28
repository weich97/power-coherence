"""Reconstruct complete-panel rate selection from released aggregate cells."""
import hashlib
import itertools
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def verify():
    manifest = json.loads((ROOT / "manifest.json").read_text())
    for name, digest in manifest["files"].items():
        if hashlib.sha256((ROOT/name).read_bytes()).hexdigest() != digest:
            raise ValueError("Changed member: " + name)
    data = json.loads((ROOT/"development_cells.json").read_text())
    config = json.loads((ROOT/"config.json").read_text())
    lock = json.loads((ROOT/"selection.json").read_text())
    expected = {(e,r,o,s,p,lr) for e,r,o,p,lr in itertools.product(
        config["epsilon_grid"],config["repairs"],config["origins"],
        ("legacy","power_coherence"),config["learning_rate_grid"])
        for s in config["origin_seeds"][o]}
    keys = [tuple(row[k] for k in ("epsilon","repair","origin","seed","representation","learning_rate")) for row in data]
    if len(keys) != len(expected) or set(keys) != expected:
        raise ValueError("Incomplete or repeated development cells")
    scores = []
    for epsilon,rep,rate in itertools.product(config["epsilon_grid"],
        ("legacy","power_coherence"),config["learning_rate_grid"]):
        rows = [r for r in data if (r["epsilon"],r["representation"],r["learning_rate"])==(epsilon,rep,rate)]
        total = 0.
        valid = True
        for row in rows:
            if row["count"] != 59 or row["finite_count"]+row["failure_count"] != 59:
                raise ValueError("Incomplete frequency count")
            if row["failure_count"]:
                if row["mean_objective"] is not None:
                    raise ValueError("A failed cell was averaged")
                valid = False
            else:
                value = row["mean_objective"]
                if not math.isfinite(value) or value < 0:
                    raise ValueError("Invalid objective mean")
                total += value/(len(config["repairs"])*len(config["origins"])*len(config["origin_seeds"][row["origin"]]))
        score = total if valid else None
        reference = next(r for r in lock["scores"] if (r["epsilon"],r["representation"],r["learning_rate"])==(epsilon,rep,rate))
        if (score is None) != (reference["score"] is None) or (valid and not math.isclose(score,reference["score"],rel_tol=1e-12,abs_tol=1e-12)):
            raise ValueError("Candidate score differs")
        scores.append(dict(epsilon=epsilon,representation=rep,learning_rate=rate,score=score))
    for selected in lock["selected"]:
        candidates = [r for r in scores if r["epsilon"]==selected["epsilon"] and r["representation"]==selected["representation"] and r["score"] is not None]
        winner = min(candidates,key=lambda r:(r["score"],r["learning_rate"]))
        if winner["learning_rate"] != selected["learning_rate"]:
            raise ValueError("Selection differs")
    print(json.dumps(dict(status="verified",aggregate_cells=len(data),candidates=len(scores),
        failed_observation_trials=sum(r["failure_count"] for r in data),selected=lock["selected"])))


if __name__ == "__main__":
    verify()
