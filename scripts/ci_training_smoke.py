"""Run the ordinary training pipeline on disposable synthetic claims."""

import argparse
import json
from math import isfinite
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import yaml

from denialguard.experiment import run_experiment
from denialguard.model_contract import MODEL_NAMES


ROOT = Path(__file__).resolve().parents[1]
CLAIM_COUNT = 5_000
SEED = 42
AS_OF_DAY = 360


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--diagnostic", type=Path, required=True, help="New JSON diagnostic file")
    args = parser.parse_args()

    status = {
        "result": "failed",
        "stage": "generate",
        "seed": SEED,
        "claim_count": CLAIM_COUNT,
        "as_of_day": AS_OF_DAY,
    }
    with args.diagnostic.open("x", encoding="utf-8") as diagnostic, TemporaryDirectory(
        prefix="denialguard-ci-training-"
    ) as directory:
        work = Path(directory)
        try:
            settings = yaml.safe_load((ROOT / "configs/simulator.yaml").read_text(encoding="utf-8"))
            settings["claim_count"] = CLAIM_COUNT
            config = work / "simulator.yaml"
            config.write_text(yaml.safe_dump(settings), encoding="utf-8")
            dataset = work / "dataset"
            subprocess.run(
                [
                    sys.executable, "-m", "denialguard.data.cli", "generate",
                    "--simulator-config", str(config),
                    "--payer-rules", str(ROOT / "configs/payer_rules.yaml"),
                    "--output-dir", str(dataset),
                    "--seed", str(SEED),
                ],
                cwd=work,
                stdout=subprocess.DEVNULL,
                check=True,
            )

            status["stage"] = "train"
            output = work / "training"
            report = run_experiment(dataset, output, as_of_day=AS_OF_DAY, seed=SEED)

            status["stage"] = "verify"
            if not report["synthetic"] or not (output / "model.joblib").is_file():
                raise RuntimeError("Expected a trained model and a synthetic evaluation")
            models = report["metrics"]["overall"]["models"]
            scores = {name: models[name]["average_precision"] for name in MODEL_NAMES}
            if any(score is None or not isfinite(score) or not 0 <= score <= 1 for score in scores.values()):
                raise RuntimeError("Expected finite holdout average precision for every model")
            status.update(
                result="passed",
                holdout_claims=report["splits"]["holdout"]["claims"],
                average_precision=scores,
            )
        finally:
            json.dump(status, diagnostic, indent=2, sort_keys=True, allow_nan=False)
            diagnostic.write("\n")

    print(json.dumps(status, sort_keys=True))


if __name__ == "__main__":
    main()
