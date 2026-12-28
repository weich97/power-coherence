"""Read-only evidence verification with independent spatial reaggregation."""
import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path


def main(scratch):
    root = Path(__file__).resolve().parent
    manifest = json.loads((root / "manifest.json").read_text())
    for name, expected in manifest["files"].items():
        if hashlib.sha256((root / name).read_bytes()).hexdigest() != expected:
            raise ValueError("Distributed file changed: " + name)
    sys.path.insert(0, str(root / "code/ai_damas_project_v2/scripts"))
    import package_feedback_gpu_outputs_v2 as verifier
    import summarize_feedback_gpu as summary
    verification = verifier.verify()
    source = root / "results/feedback_gpu_v1"
    if scratch.exists():
        raise FileExistsError("Choose a new scratch directory")
    scratch.mkdir(parents=True)
    shutil.copytree(source / "endpoints", scratch / "endpoints")
    summary.main(scratch)
    actual = json.loads((scratch / "analysis.json").read_text())
    expected = json.loads((source / "analysis.json").read_text())
    if actual != expected:
        raise ValueError("Independent summary differs from the distributed evidence")
    result = dict(status="verified", distributed_files=len(manifest["files"]),
                  numerical_coverage=verification, independent_summary_equal=True)
    (scratch / "verification.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scratch", type=Path, required=True)
    main(parser.parse_args().scratch.resolve())
