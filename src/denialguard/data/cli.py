"""Generate, validate, and publish the Milestone 1 Parquet files."""

import argparse
import hashlib
import json
from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory

import pyarrow.parquet as pq
import yaml

from denialguard.data.fallback_generator import generate_claims
from denialguard.data.metrics import summarize_claims
from denialguard.data.simulator import simulate_claims
from denialguard.data.validate import (
    CLAIMS_SCHEMA,
    ORACLE_SCHEMA,
    to_table,
    validate_claims,
    validate_oracle,
)


def _read_config(path: Path) -> tuple[dict, dict]:
    content = path.read_bytes()
    config = yaml.safe_load(content)
    if not isinstance(config, dict) or not config.get("version"):
        raise ValueError(f"{path} must contain a configuration mapping with a version")
    return config, {"version": config["version"], "sha256": hashlib.sha256(content).hexdigest()}


def _file_hash(path: Path) -> str:
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def _generate(args: argparse.Namespace) -> dict:
    if args.output_dir.exists():
        raise ValueError(f"Output directory already exists: {args.output_dir}")
    settings, simulator_config = _read_config(args.simulator_config)
    payer_rules, payer_config = _read_config(args.payer_rules)
    seed = settings["seed"] if args.seed is None else args.seed
    if type(seed) is not int:
        raise ValueError("Seed must be an integer")
    start_date = date.fromisoformat(settings["start_date"])
    simulation_days = settings["simulation_days"]
    expected_count = settings["claim_count"]

    submitted = generate_claims(settings, seed=seed)
    claims, oracle = simulate_claims(submitted, settings, payer_rules, seed=seed + 1)
    claims_table = to_table(claims, CLAIMS_SCHEMA)
    oracle_table = to_table(oracle, ORACLE_SCHEMA)

    args.output_dir.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".denialguard-", dir=args.output_dir.parent) as staging:
        stage = Path(staging) / "output"
        stage.mkdir()
        claims_path = stage / "claims.parquet"
        oracle_path = stage / "oracle.parquet"
        pq.write_table(claims_table, claims_path, compression="zstd")
        pq.write_table(oracle_table, oracle_path, compression="zstd")
        written_claims = pq.ParquetFile(claims_path).read()
        written_oracle = pq.ParquetFile(oracle_path).read()
        validate_claims(
            written_claims,
            start_date=start_date,
            simulation_days=simulation_days,
            expected_count=expected_count,
        )
        validate_oracle(written_oracle, written_claims)

        manifest = {
            "seed": seed,
            "simulator_seed": seed + 1,
            "simulation_start": start_date.isoformat(),
            "simulation_days": simulation_days,
            "configs": {"simulator": simulator_config, "payer_rules": payer_config},
            "files": {
                claims_path.name: {"sha256": _file_hash(claims_path)},
                oracle_path.name: {"sha256": _file_hash(oracle_path)},
            },
            "metrics": summarize_claims(
                written_claims,
                start_date=start_date,
                payer_rules=payer_rules,
            ),
        }
        (stage / "manifest.json").write_text(
            json.dumps(manifest, indent=2, sort_keys=True, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        stage.rename(args.output_dir)
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(prog="denialguard")
    commands = parser.add_subparsers(dest="command", required=True)
    generate = commands.add_parser("generate", help="Generate and validate synthetic claims")
    generate.add_argument("--output-dir", type=Path, required=True)
    generate.add_argument("--seed", type=int, help="Override the simulator YAML seed")
    generate.add_argument("--simulator-config", type=Path, default=Path("configs/simulator.yaml"))
    generate.add_argument("--payer-rules", type=Path, default=Path("configs/payer_rules.yaml"))
    args = parser.parse_args()
    try:
        manifest = _generate(args)
    except (KeyError, OSError, TypeError, ValueError, yaml.YAMLError) as error:
        parser.error(str(error))
    print(json.dumps(manifest, indent=2, sort_keys=True, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
