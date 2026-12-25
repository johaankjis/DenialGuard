"""Run one retraining decision for an ephemeral runner.

Each run handles one request in its own work directory:

    WORK/state/        ledger and MLflow store, restored from a checkpoint
    WORK/output/       decision.json and summary.md
    WORK/checkpoint/   the next checkpoint, written only after a new decision

A run monitors one simulated day, trains at most one challenger, and applies the
Milestone 4 gate. Days skipped since the previous run are not backfilled, except
that a monthly trigger falling on a skipped day still counts.

Outcomes are ``promoted``, ``champion_retained``, ``deferred`` (a trigger is
pending until a fresh labeled holdout exists), and ``not_triggered``. All of them
succeed. Invalid data or inconsistent state fails and writes no decision.

Repeating a run ID returns its recorded decision. An interrupted run can resume
in the same work directory, or start again from the previous checkpoint.
"""

import argparse
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import asdict
from datetime import timedelta
from fcntl import LOCK_EX, LOCK_NB, flock
from functools import cache
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import signal
import socket
import sqlite3
import subprocess
import sys
import time
from urllib.error import URLError
from urllib.request import ProxyHandler, build_opener

from ..features.splits import split_windows
from ..tracking import TrackingError, _mlflow_session, _source_revision, report_text
from .checkpoint import (
    LEDGER_FILE,
    WORKFLOW_PATH,
    CheckpointError,
    create_checkpoint,
    file_sha256,
    restore_checkpoint,
    select_checkpoint,
)
from .contract import REFERENCE_URI, SETTINGS
from .drift import fit_reference, measure_drift
from .ledger import canonical, open_ledger
from .monitoring import performance
from .register import EVENT_TAG, LIFECYCLE_TAG, REGISTERED_NAME, Registry
from .replay import ReplayData, digest, emit, monitoring_id, prediction, retrain, trigger_names

ROOT = Path(__file__).resolve().parents[3]
EXPERIMENT = "denialguard-retraining"
SCHEMA_VERSION = 1
TRIGGERS = ("manual", "schedule")
PROMOTED, RETAINED, DEFERRED, NOT_TRIGGERED = (
    "promoted", "champion_retained", "deferred", "not_triggered",
)
# The share of denied claims must be plausible for the synthetic generator.
LABEL_RATE_BOUNDS = (0.01, 0.5)
_CONFIG_FILES = {
    "simulator": ROOT / "configs/simulator.yaml",
    "payer_rules": ROOT / "configs/payer_rules.yaml",
}
_LEDGER_DIR, _LEDGER_NAME = LEDGER_FILE.split("/")
_MODEL_URI = re.compile(r"models:/denialguard-[a-z-]+/[1-9][0-9]*")
_RUN_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}")


class RetrainError(RuntimeError):
    """The request, dataset, or stored state is not valid."""


def parse_day(value: str) -> int:
    """Parse an explicit simulated day. An empty value means nobody configured it."""
    if not value.strip():
        raise RetrainError(
            "as_of_day is not configured. Scheduled runs need the repository variable "
            "DENIALGUARD_SCHEDULE_AS_OF_DAY"
        )
    if not re.fullmatch(r"[0-9]{1,4}", value):
        raise RetrainError("as_of_day must be a whole number of simulated days")
    day = int(value)
    if not SETTINGS.first_day <= day <= SETTINGS.last_day:
        raise RetrainError(
            f"as_of_day must be from {SETTINGS.first_day} to {SETTINGS.last_day}, not {day}"
        )
    return day


def load_dataset(directory: Path, as_of_day: int) -> ReplayData:
    """Validate the synthetic dataset and return only what is available on the day."""
    manifest = json.loads((directory / "manifest.json").read_bytes())
    configs = {name: file_sha256(path) for name, path in _CONFIG_FILES.items()}
    if {name: item["sha256"] for name, item in manifest["configs"].items()} != configs:
        raise RetrainError("The dataset was not generated from this commit's synthetic configs")
    data = ReplayData(directory, as_of_day)
    known = data.mature(as_of_day, (0, as_of_day))["denied"]
    low, high = LABEL_RATE_BOUNDS
    if known.empty or not low <= known.mean() <= high:
        raise RetrainError(f"The denial rate of mature claims is outside {low} to {high}")
    return data


def run_retraining(
    *,
    work_root: Path,
    dataset_dir: Path,
    as_of_day: int,
    trigger: str,
    run_id: str,
    repository: str,
    source_sha: str,
    checkpoint_dir: Path | None = None,
    checkpoint_run_id: str | None = None,
    checkpoint_sha: str | None = None,
    bootstrap: bool = False,
) -> dict:
    """Make or repeat one decision and return the values that a workflow needs."""
    if trigger not in TRIGGERS:
        raise RetrainError(f"Unknown trigger {trigger!r}")
    if not _RUN_ID.fullmatch(run_id):
        raise RetrainError("The run ID may hold only letters, digits, hyphens, and underscores")
    if _source_revision() != (source_sha, False):
        raise RetrainError("The checkout must be clean and at the requested source commit")
    if checkpoint_dir is not None and not (checkpoint_run_id and checkpoint_sha):
        raise RetrainError("Restoring a checkpoint requires its trusted run ID and commit")
    if checkpoint_dir is None and not bootstrap:
        raise RetrainError(
            "No checkpoint was found. Starting a new champion history needs an explicit bootstrap"
        )
    request = {"run_id": run_id, "trigger": trigger, "as_of_day": as_of_day}
    source = {
        "repository": repository, "commit": source_sha, "workflow": WORKFLOW_PATH, "run_id": run_id,
    }
    parent = None if checkpoint_dir is None else {
        "run_id": checkpoint_run_id, "commit": checkpoint_sha,
        "manifest_sha256": file_sha256(checkpoint_dir / "manifest.json"),
    }
    with _work_directory(work_root, {**request, "source": source, "parent": parent}) as work:
        shutil.rmtree(work / "output", ignore_errors=True)
        data = load_dataset(dataset_dir, as_of_day)
        state_dir = work / "state"
        manifest = None
        if checkpoint_dir is not None:
            _require_ancestor(checkpoint_sha)
            expected = {
                "repository": repository, "commit": checkpoint_sha,
                "workflow": WORKFLOW_PATH, "run_id": checkpoint_run_id,
            }
            if not state_dir.exists():
                # Move the manifest in with the state, so that both appear together.
                manifest = restore_checkpoint(checkpoint_dir, state_dir, expected_source=expected)
        elif not _has_state(state_dir):
            # Nothing was committed, so any partial bootstrap can be discarded.
            shutil.rmtree(state_dir, ignore_errors=True)

        with open_ledger(state_dir / _LEDGER_DIR) as ledger:
            state = ledger.state()
            if manifest is not None:
                if state is None or manifest["state"] != describe_state(state, ledger.events()):
                    raise RetrainError("The checkpoint manifest does not describe its ledger")
                if ledger.db.execute("SELECT count(*) FROM pending").fetchone()[0]:
                    raise RetrainError("The checkpoint contains an unfinished operation")
            if state is not None:
                verify_state(state, ledger.events(), identity=_identity(data))
            decision = _recorded_decision(ledger, request, source)
            if decision is None:
                if bootstrap and checkpoint_dir is not None:
                    raise RetrainError("A checkpoint already exists, so bootstrap is not allowed")
                if state is not None and as_of_day <= state["last_day"]:
                    raise RetrainError(
                        f"as_of_day {as_of_day} must be later than the last decision, "
                        f"on day {state['last_day']}"
                    )
            replayed = decision is not None
            with tracking_server(state_dir / "mlflow", work / "mlflow-server.log") as uri:
                registry = Registry(uri, EXPERIMENT)
                if state is None:
                    state = seed_state(
                        registry, ledger, data, source,
                        candidates=_train_seed(dataset_dir, work / "bootstrap", uri),
                    )
                verify_registry(registry, ledger, state)
                if decision is None:
                    decision = decide(registry, ledger, data, state, request, source)
                    state = ledger.state()
                    verify_state(state, ledger.events(), identity=_identity(data))
                    verify_registry(registry, ledger, state)
            description = describe_state(state, ledger.events())

        # A decision restored from the checkpoint is already published in it.
        parent_sequence = _parent_sequence(checkpoint_dir)
        created = description["sequence"] > parent_sequence
        if created:
            create_checkpoint(
                state_dir, work / "checkpoint", source=source, parent=parent,
                dataset=decision["dataset"], state=description,
            )
        return _publish(work / "output", decision, description, replayed, created)


def seed_state(registry, ledger, data, source, *, candidates: dict, settings=SETTINGS) -> dict:
    """Start the champion history from the day-360 logistic regression baseline."""
    seed = candidates["logistic_regression"]
    if f"models:/{seed['name']}/{seed['version']}" != REFERENCE_URI:
        raise RetrainError("The baseline must be version 1 of a new registry")
    bounds = split_windows(settings.first_day)["holdout"]
    cohort = data.mature(settings.first_day, bounds)
    features = data.features.loc[cohort.index]
    metrics = performance(
        cohort, prediction(registry.load(REFERENCE_URI), features),
        reference_ap=None, settings=settings,
    )
    champion = {
        "model_uri": REFERENCE_URI, "run_id": seed["run_id"], "development_end": bounds[0] - 1,
        "reference_ap": metrics["ap"], "reference_window": bounds,
        "effective_day": settings.first_day, "baseline": True,
    }
    state = {
        "identity": _identity(data), "sequence": 0, "last_day": settings.first_day - 1,
        "champion": champion, "expected_payers": sorted(cohort["payer_id"].unique()),
        "last_gate_end": bounds[1], "drift_reference": fit_reference(features, settings=settings),
        "history": [{
            "as_of_day": settings.first_day, "reason": "reference_seed",
            "previous": None, "current": champion,
        }],
        "pending_triggers": [], "trigger_first_seen": {}, "lineage": _lineage(data, source),
    }
    record = emit(registry, ledger, {
        "event_id": monitoring_id(state, settings.first_day, "seed"), "kind": "seed",
        "as_of_day": settings.first_day, "champion": champion, "challenger_gate_passed": False,
        "lineage": state["lineage"], "reference_performance": metrics,
        "drift_reference": state["drift_reference"],
    })
    ledger.commit(state, [record])
    return ledger.state()


def decide(registry, ledger, data, state, request, source, *, settings=SETTINGS) -> dict:
    """Monitor one day, retrain if a trigger and a fresh holdout exist, and commit."""
    day, last_day = request["as_of_day"], state["last_day"]
    champion_before = state["champion"]
    previous_champion = state["history"][-1]["previous"]
    windows = split_windows(day)
    splits = data.splits(day, windows)
    holdout = data.claims.loc[splits["holdout"]]
    load = cache(registry.load)
    scores = prediction(load(champion_before["model_uri"]), data.features.loc[holdout.index])
    metrics = performance(
        holdout, scores, reference_ap=champion_before["reference_ap"], settings=settings
    )
    input_window = (day - settings.monitoring_days + 1, day)
    observed = data.claims.index[data.days.between(*input_window)]
    drift = measure_drift(state["drift_reference"], data.features.loc[observed], settings=settings)

    manual_days = [day] if request["trigger"] == "manual" else []
    triggers = trigger_names(day, settings, manual_days, drift, metrics)
    monthly_due = any(
        (tick - settings.first_day) % settings.monthly_days == 0
        for tick in range(last_day + 1, day + 1)
    )
    if monthly_due and "monthly" not in triggers:
        triggers.insert(0, "monthly")
    for name in triggers:
        if name not in state["pending_triggers"]:
            state["pending_triggers"].append(name)
            state["trigger_first_seen"][name] = day
    pending, first_seen = list(state["pending_triggers"]), dict(state["trigger_first_seen"])

    used_until = max(champion_before["development_end"], state["last_gate_end"])
    fresh = windows["holdout"][0] > used_until
    unlabeled = [name for name, ids in splits.items() if ids.empty]
    as_of_date = (data.start + timedelta(days=day)).isoformat()
    monitor = {
        "event_id": monitoring_id(state, day, "monitoring"), "kind": "monitoring",
        "as_of_day": day, "as_of_date": as_of_date,
        "latest_mature_submission_day": day - settings.maturity_days,
        "latest_available_adjudication_day": day,
        "lineage": _lineage(data, source), "champion": champion_before, "challenger": None,
        "triggers": triggers, "pending_triggers": pending,
        "holdout_window": windows["holdout"], "input_window": input_window,
        "input_count": len(observed), "drift": drift, "performance": metrics,
        "fresh_holdout_available": fresh and not unlabeled,
    }
    records = [emit(registry, ledger, monitor)]
    event, deferral = None, None
    if not pending:
        outcome = NOT_TRIGGERED
    elif not fresh or unlabeled:
        outcome = DEFERRED
        deferral = {
            "reason": "labels_unavailable" if fresh else "fresh_holdout_unavailable",
            "windows_without_labels": unlabeled,
            "earliest_fresh_day": max(day, day + used_until + 1 - windows["holdout"][0]),
        }
    else:
        event = retrain(registry, ledger, data, state, monitor, settings, scores)
        records.append(event)
        outcome = PROMOTED if event["gate"]["promote"] else RETAINED

    state["last_day"] = day
    state["sequence"] += 1
    decision = json.loads(canonical({
        "schema_version": SCHEMA_VERSION,
        "synthetic": True,
        "kind": "decision",
        "event_id": monitoring_id(state, day, "decision"),
        "sequence": state["sequence"],
        "outcome": outcome,
        "request": request,
        "source": source,
        "dataset": _dataset(data),
        "settings": asdict(settings),
        "as_of_day": day,
        "as_of_date": as_of_date,
        "previous_as_of_day": last_day,
        "unmonitored_days": max(0, day - last_day - 1),
        "latest_mature_submission_day": day - settings.maturity_days,
        "windows": windows,
        "split_counts": {name: len(ids) for name, ids in splits.items()},
        "triggers": triggers,
        "trigger_first_seen": first_seen,
        "pending_after": state["pending_triggers"],
        "deferral": deferral,
        "monitoring": {
            "event_id": monitor["event_id"], "run_id": records[0]["run_id"],
            "input_window": input_window, "input_count": len(observed),
            "drift": drift, "champion_performance": metrics,
        },
        "gate": event and event["gate"],
        "challenger": event and event["challenger"],
        "challenger_performance": event and event["challenger_performance"],
        "champion_before": champion_before,
        "champion_after": state["champion"],
        # The model a rollback would restore after this decision.
        "previous_champion": champion_before if outcome == PROMOTED else previous_champion,
        "deployment": {"deployed": False, "eligible": outcome == PROMOTED},
    }))
    ledger.commit(state, [*records, decision])
    return decision


def verify_state(state: dict, events: list[dict], *, identity: str) -> None:
    """Require the ledger state, champion history, and decisions to agree."""
    def check(valid: bool, problem: str) -> None:
        if not valid:
            raise RetrainError(f"Inconsistent retraining state: {problem}")

    try:
        check(state["identity"] == identity, "it belongs to another dataset or configuration")
        history = state["history"]
        check(history[0]["reason"] == "reference_seed" and history[0]["previous"] is None,
              "the champion history has no baseline")
        check(all(new["previous"] == old["current"] for old, new in zip(history, history[1:])),
              "the champion history is broken")
        check(history[-1]["current"] == state["champion"], "the champion is not the latest one")
        check(all(_MODEL_URI.fullmatch(item["current"]["model_uri"]) for item in history),
              "a champion reference is not an immutable model version")
        check(set(state["pending_triggers"]) == set(state["trigger_first_seen"]),
              "the pending triggers have no first day")
        check(len({event["event_id"] for event in events}) == len(events), "events are repeated")
        decisions = [event for event in events if event["kind"] == "decision"]
        check([item["sequence"] for item in decisions] == list(range(1, state["sequence"] + 1)),
              "decisions are missing")
        days = [SETTINGS.first_day - 1, *(item["as_of_day"] for item in decisions)]
        check(all(old < new for old, new in zip(days, days[1:])) and days[-1] == state["last_day"],
              "decision days are out of order")
        champion = history[0]["current"]
        for item in decisions:
            check(item["champion_before"] == champion, "a decision used a different champion")
            champion = item["champion_after"]
            check((item["outcome"] == PROMOTED) == (champion != item["champion_before"]),
                  "a decision outcome does not match its champion")
        check(champion == state["champion"], "the last decision has a different champion")
        promotions = [item for item in decisions if item["outcome"] == PROMOTED]
        check(len(promotions) == len(history) - 1, "a promotion is missing from the history")
        if decisions:
            check(decisions[-1]["pending_after"] == state["pending_triggers"],
                  "the pending triggers differ from the last decision")
        check(state["champion"]["development_end"] < state["last_gate_end"] < state["last_day"],
              "the last gate window is invalid")
    except (AttributeError, IndexError, KeyError, TypeError) as error:
        raise RetrainError(f"Malformed retraining state: {error!r}") from error


def verify_registry(registry, ledger, state: dict) -> None:
    """Require the registry to hold exactly the champions in the ledger's history."""
    versions = registered_versions(registry)
    history = {item["current"]["model_uri"]: item["current"] for item in state["history"]}
    unfinished = {row[0] for row in ledger.db.execute("SELECT id FROM pending")}
    for uri, champion in history.items():
        version = versions.get(uri)
        if version is None or version["run_id"] != champion["run_id"]:
            raise RetrainError(f"The registry does not hold the recorded champion {uri}")
        if not champion["baseline"] and version["tags"].get(LIFECYCLE_TAG) != "verified":
            raise RetrainError(f"The registered champion {uri} was never verified")
    for uri, version in versions.items():
        name, number = uri.removeprefix("models:/").split("/")
        # Version 1 comes from the bootstrap. An interrupted promotion resumes by event ID.
        if (
            name == REGISTERED_NAME and number != "1" and uri not in history
            and version["tags"].get(EVENT_TAG) not in unfinished
        ):
            raise RetrainError(f"The registry holds {uri}, which no decision promoted")


def registered_versions(registry) -> dict[str, dict]:
    with _mlflow_session(registry.tracking_uri) as mlflow:
        client = mlflow.MlflowClient()
        return {
            f"models:/{model.name}/{version.version}": {
                "run_id": version.run_id, "tags": dict(version.tags),
            }
            for model in client.search_registered_models(max_results=100)
            for version in client.search_model_versions(f"name = '{model.name}'", max_results=1000)
        }


def describe_state(state: dict, events: list[dict]) -> dict:
    """Summarize the ledger for the checkpoint manifest."""
    decisions = [event for event in events if event["kind"] == "decision"]
    last = decisions[-1] if decisions else None
    return json.loads(canonical({
        "identity": state["identity"],
        "sequence": state["sequence"],
        "as_of_day": state["last_day"],
        "champion": state["champion"],
        "previous_champion": state["history"][-1]["previous"],
        "last_gate_end": state["last_gate_end"],
        "pending_triggers": state["pending_triggers"],
        "trigger_first_seen": state["trigger_first_seen"],
        "last_decision": last and {
            "event_id": last["event_id"], "sha256": digest(last), "outcome": last["outcome"],
            "run_id": last["request"]["run_id"], "windows": last["windows"],
        },
    }))


def summary_markdown(decision: dict, *, replayed: bool = False) -> str:
    """Describe a decision for the GitHub Actions run page."""
    def number(value) -> str:
        return "n/a" if value is None else f"{value:.4f}"

    title = {
        PROMOTED: "Challenger promoted", RETAINED: "Champion kept",
        DEFERRED: "Retraining deferred", NOT_TRIGGERED: "No retraining needed",
    }[decision["outcome"]]
    monitoring, gate = decision["monitoring"], decision["gate"]
    performance_now = monitoring["champion_performance"]
    feature, psi = max(monitoring["drift"]["psi"].items(), key=lambda item: item[1])
    previous = decision["previous_champion"]
    challenger = decision["challenger"]
    dataset = decision["dataset"]
    versions = ", ".join(f"{name} {item['version']}" for name, item in sorted(dataset["configs"].items()))
    lines = [
        f"## {title}: simulated day {decision['as_of_day']}", "",
        "All results are for synthetic claims. Nothing was deployed.", "",
    ]
    if replayed:
        lines += ["This run ID already had a decision, which is repeated here.", ""]
    lines += [
        "| Item | Value |", "| --- | --- |",
        f"| Champion before | `{decision['champion_before']['model_uri']}` |",
        f"| Champion after | `{decision['champion_after']['model_uri']}` |",
        f"| Previous champion | {'`' + previous['model_uri'] + '`' if previous else 'none'} |",
        f"| Request | {decision['request']['trigger']}, run {decision['request']['run_id']} |",
        f"| Triggers | {', '.join(decision['trigger_first_seen']) or 'none'} |",
        f"| Pending triggers | {', '.join(decision['pending_after']) or 'none'} |",
        f"| Champion AP now / at promotion | {number(performance_now['ap'])} / "
        f"{number(decision['champion_before']['reference_ap'])} |",
        f"| Largest PSI | {number(psi)} ({feature}) |",
        f"| Unmonitored days since last run | {decision['unmonitored_days']} |",
        f"| Source commit | `{decision['source']['commit']}` |",
        f"| Dataset configuration versions | {versions} |",
        f"| Claims SHA-256 | `{dataset['claims_sha256']}` |",
        f"| Manifest SHA-256 | `{dataset['manifest_sha256']}` |",
        f"| Monitoring MLflow run | `{monitoring['run_id']}` |",
        "| Actions artifacts | `denialguard-retrain-decision`, `denialguard-retrain-checkpoint` |",
    ]
    if challenger:
        lines += [
            f"| Challenger model | `{challenger['model_uri']}` |",
            f"| Challenger MLflow run | `{challenger['run_id']}` |",
        ]
    lines.append("")
    if decision["deferral"]:
        lines += [
            f"The triggers stay pending: {decision['deferral']['reason'].replace('_', ' ')}. "
            f"The earliest day with a fresh holdout is {decision['deferral']['earliest_fresh_day']}.",
            "",
        ]
    lines += ["| Window | Days | Mature claims |", "| --- | --- | ---: |"]
    lines += [
        f"| {name} | {bounds[0]}–{bounds[1]} | {decision['split_counts'][name]} |"
        for name, bounds in sorted(decision["windows"].items(), key=lambda item: item[1])
    ]
    if gate:
        interval = gate["ap_delta_interval"]
        lines += [
            "", "| Gate | Result |", "| --- | --- |",
            *(f"| {name} | {status} |" for name, status in gate["gates"].items()), "",
            f"Holdout AP: champion {number(gate['champion_ap'])}, challenger "
            f"{number(gate['challenger_ap'])}, difference {number(gate['ap_delta'])}, 95% interval "
            f"{'n/a' if interval is None else ' to '.join(map(number, interval))}. "
            f"Challenger calibration error: {number(gate['challenger_ece'])}.",
        ]
        lines += ["", *(f"- {reason}" for reason in gate["reasons"])] if gate["reasons"] else []
    return "\n".join(lines) + "\n"


@contextmanager
def tracking_server(storage: Path, log_path: Path) -> Iterator[str]:
    """Run the project's loopback MLflow launcher on a free port with this storage."""
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]
    uri = f"http://127.0.0.1:{port}"
    opener = build_opener(ProxyHandler({}))
    with log_path.open("w") as log:
        process = subprocess.Popen(
            [str(ROOT / "scripts/mlflow_server.sh"), "--storage-dir", str(storage),
             "--port", str(port)],
            stdout=log, stderr=subprocess.STDOUT, start_new_session=True,
        )
        try:
            deadline = time.monotonic() + 120
            while True:
                try:
                    with opener.open(f"{uri}/health", timeout=2) as response:
                        if response.read() == b"OK":
                            break
                except (URLError, OSError):
                    pass
                if process.poll() is not None or time.monotonic() > deadline:
                    raise RetrainError(f"The MLflow server did not start; see {log_path}")
                time.sleep(0.2)
            yield uri
        finally:
            _stop(process)


def _stop(process: subprocess.Popen) -> None:
    for sent in (signal.SIGTERM, signal.SIGKILL):
        try:
            os.killpg(process.pid, sent)
        except ProcessLookupError:
            break
        try:
            process.wait(timeout=20)
            break
        except subprocess.TimeoutExpired:
            continue
    process.wait()


@contextmanager
def _work_directory(root: Path, request: dict) -> Iterator[Path]:
    """Lock a directory for one request, refusing repositories and unrelated content."""
    root = root.resolve()
    if root == ROOT or ROOT in root.parents or root in ROOT.parents:
        raise RetrainError("The work directory must be outside the repository")
    lock_path = root / "retrain.lock"
    if root.exists() and any(root.iterdir()) and not lock_path.is_file():
        raise RetrainError(f"The work directory is not empty: {root}")
    root.mkdir(parents=True, exist_ok=True)
    with lock_path.open("a") as lock:
        try:
            flock(lock, LOCK_EX | LOCK_NB)
        except BlockingIOError as error:
            raise RetrainError("Another retraining process is using this work directory") from error
        path = root / "request.json"
        text = report_text(request)
        if not path.exists():
            partial = root / "request.json.partial"
            partial.write_text(text, encoding="utf-8")
            partial.rename(path)
        elif path.read_text(encoding="utf-8") != text:
            raise RetrainError("This work directory belongs to a different request")
        yield root


def _train_seed(dataset_dir: Path, output_dir: Path, uri: str) -> dict:
    """Train and register the Milestone 3 day-360 candidates in the isolated registry."""
    from ..experiment import run_experiment

    shutil.rmtree(output_dir, ignore_errors=True)
    report = run_experiment(
        dataset_dir, output_dir, as_of_day=SETTINGS.first_day, seed=SETTINGS.training_seed,
        tracking_uri=uri, experiment_name=EXPERIMENT,
    )
    return report["mlflow"]["candidates"]


def _has_state(state_dir: Path) -> bool:
    path = state_dir / LEDGER_FILE
    if not path.is_file():
        return False
    connection = sqlite3.connect(path)
    try:
        return connection.execute("SELECT count(*) FROM state").fetchone()[0] == 1
    except sqlite3.OperationalError:  # The tables were never created.
        return False
    finally:
        connection.close()


def _parent_sequence(checkpoint_dir: Path | None) -> int:
    if checkpoint_dir is None:
        return 0
    return json.loads((checkpoint_dir / "manifest.json").read_bytes())["state"]["sequence"]


def _recorded_decision(ledger, request: dict, source: dict) -> dict | None:
    for event in ledger.events():
        if event["kind"] == "decision" and event["request"]["run_id"] == request["run_id"]:
            if event["request"] != request or event["source"] != source:
                raise RetrainError("This run ID already has a decision for a different request")
            return event
    return None


def _require_ancestor(commit: str) -> None:
    result = subprocess.run(
        ["git", "merge-base", "--is-ancestor", commit, "HEAD"], cwd=ROOT, capture_output=True
    )
    if result.returncode:
        raise RetrainError("The checkpoint commit is not an ancestor of this source commit")


def _dataset(data) -> dict:
    return {
        "claims_sha256": data.lineage["claims_sha256"],
        "manifest_sha256": data.lineage["manifest_sha256"],
        "configs": data.lineage["generator_configs"],
        "simulation_start": data.start.isoformat(),
    }


def _identity(data) -> str:
    # The source commit may advance between decisions, so it is recorded per decision instead.
    return digest({
        "dataset": _dataset(data), "settings": asdict(SETTINGS), "experiment": EXPERIMENT,
    })[:24]


def _lineage(data, source: dict) -> dict:
    return {**_dataset(data), "settings": asdict(SETTINGS), "source": source}


def _publish(
    output: Path, decision: dict, description: dict, replayed: bool, created: bool
) -> dict:
    output.mkdir()
    content = report_text(decision).encode()
    (output / "decision.json").write_bytes(content)
    (output / "summary.md").write_text(
        summary_markdown(decision, replayed=replayed), encoding="utf-8"
    )
    return {
        "outcome": decision["outcome"],
        "as_of_day": decision["as_of_day"],
        # A repeated promotion must not replace a newer champion.
        "release": decision["outcome"] == PROMOTED
        and decision["champion_after"] == description["champion"],
        "champion_ref": decision["champion_before"]["model_uri"],
        "candidate_ref": decision["champion_after"]["model_uri"],
        "decision_sha256": hashlib.sha256(content).hexdigest(),
        "checkpoint_created": created,
        "replayed": replayed,
    }


def _write_outputs(path: Path | None, values: dict) -> None:
    if path is None:
        return
    with path.open("a", encoding="utf-8") as file:
        for key, value in values.items():
            file.write(f"{key}={str(value).lower() if isinstance(value, bool) else value}\n")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    select = commands.add_parser("select-checkpoint", help="Find the latest trusted checkpoint")
    select.add_argument("--repository", required=True)
    select.add_argument("--ref", required=True)
    run = commands.add_parser("run", help="Make one retraining decision")
    run.add_argument("--work-root", type=Path, required=True)
    run.add_argument("--dataset-dir", type=Path, required=True)
    run.add_argument("--as-of-day", required=True)
    run.add_argument("--trigger", choices=TRIGGERS, required=True)
    run.add_argument("--run-id", required=True)
    run.add_argument("--repository", required=True)
    run.add_argument("--source-sha", required=True)
    run.add_argument("--checkpoint-dir", type=Path)
    run.add_argument("--checkpoint-run-id")
    run.add_argument("--checkpoint-sha")
    run.add_argument("--bootstrap", action="store_true")
    day = commands.add_parser("check-day", help="Check an as-of day before any other work")
    day.add_argument("--as-of-day", required=True)
    for command in (select, run):
        command.add_argument("--github-output", type=Path)
    args = parser.parse_args(argv)
    try:
        if args.command == "check-day":
            print(parse_day(args.as_of_day))
            return 0
        if args.command == "select-checkpoint":
            values = select_checkpoint(args.repository, args.ref) or {}
        else:
            values = run_retraining(
                work_root=args.work_root, dataset_dir=args.dataset_dir,
                as_of_day=parse_day(args.as_of_day), trigger=args.trigger, run_id=args.run_id,
                repository=args.repository, source_sha=args.source_sha,
                checkpoint_dir=args.checkpoint_dir, checkpoint_run_id=args.checkpoint_run_id,
                checkpoint_sha=args.checkpoint_sha, bootstrap=args.bootstrap,
            )
        _write_outputs(args.github_output, values)
        print(json.dumps(values, indent=2, sort_keys=True))
    except (
        CheckpointError, KeyError, OSError, RuntimeError, TrackingError, TypeError, ValueError,
        sqlite3.Error,
    ) as error:
        print(f"Retraining failed, and no decision was published: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
