"""Export synthetic replay evidence and plots from committed journal events."""

import csv
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from ..tracking import report_text

POLICY_DAY = 450
FIRST_MATURE_POLICY_DAY = 480


def write_reports(output, state, events, frozen_comparison=None):
    timeline = [event for event in events if event["kind"] == "monitoring"]
    decisions = [event for event in events if event["kind"] == "retraining"]
    seed = next(event for event in events if event["kind"] == "seed")
    report = {
        "synthetic": True,
        "state": state,
        "milestone_3": {
            "comparison_run": seed["frozen_day_360_comparison_run"],
            "model_uris": seed["frozen_day_360_candidates"],
        },
        "monitoring_count": len(timeline),
        "retrainings": decisions,
        "rollbacks": [event for event in events if event["kind"] == "rollback"],
        "first_triggers": {
            name: next((event["as_of_day"] for event in timeline if name in event["triggers"]), None)
            for name in ("monthly", "input_drift", "performance_decline", "manual")
        },
        "first_triggers_with_post_policy_labels": {
            name: next((event["as_of_day"] for event in timeline
                        if event["as_of_day"] >= FIRST_MATURE_POLICY_DAY and name in event["triggers"]), None)
            for name in ("input_drift", "performance_decline")
        },
    }
    if frozen_comparison:
        frozen = json.loads(frozen_comparison.read_text())
        report["milestone_3"]["windows"] = frozen["splits"]
        report["milestone_3"]["metrics"] = frozen["metrics"]
    (output / "summary.json").write_text(report_text(report))
    with (output / "events.jsonl").open("w") as file:
        for event in events:
            file.write(json.dumps(event, sort_keys=True, allow_nan=False) + "\n")
    rows = []
    for event in timeline:
        metrics = event["performance"]
        frozen = event["frozen_baseline_performance"]
        row = {
            "as_of_day": event["as_of_day"],
            "latest_mature_submission_day": event["latest_mature_submission_day"],
            "champion_uri": event["champion"]["model_uri"],
            "champion_reference_ap": event["champion"]["reference_ap"],
            "champion_ap": metrics["ap"],
            "frozen_baseline_ap": frozen["ap"],
            "prevalence": metrics["prevalence"],
            "max_psi": max(event["drift"]["psi"].values()),
            "triggers": ",".join(event["triggers"]),
        }
        for group in ("affected", "unaffected"):
            cohort = metrics["payer_b"][group]
            row[f"payer_b_{group}_ap"] = cohort["ap"]
            row[f"payer_b_{group}_prevalence"] = cohort["prevalence"]
            row[f"payer_b_{group}_frozen_ap"] = frozen["payer_b"][group]["ap"]
        rows.append(row)
    with (output / "monitoring.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    plot(output, rows, decisions, state["history"])


def plot(output, rows, decisions, history):
    days = [row["as_of_day"] for row in rows]
    fig, axes = plt.subplots(4, 1, figsize=(11, 11), sharex=True, layout="constrained")
    for axis, fields in zip(axes, (
        {"prevalence": "All claims", "payer_b_affected_prevalence": "Payer B affected",
         "payer_b_unaffected_prevalence": "Payer B unaffected"},
        {"champion_ap": "Champion", "frozen_baseline_ap": "Frozen logistic v1"},
        {"payer_b_affected_ap": "Payer B affected", "payer_b_unaffected_ap": "Payer B unaffected"},
        {"max_psi": "Maximum feature PSI"},
    )):
        for key, label in fields.items():
            axis.plot(days, [row[key] for row in rows], label=label)
        axis.axvline(POLICY_DAY, color="0.5", linestyle=":", label="Payer B policy change")
        axis.axvline(FIRST_MATURE_POLICY_DAY, color="0.5", linestyle="--", label="First mature policy labels")
        for change in history:
            if change["reason"] == "promotion":
                axis.axvline(change["as_of_day"], color="tab:green", alpha=0.35)
        axis.grid(alpha=0.2)
    for decision in decisions:
        accepted = decision["decision"] == "promote"
        axes[1].scatter(decision["as_of_day"], decision["challenger_performance"]["ap"],
                        marker="^" if accepted else "x", color="tab:green" if accepted else "tab:red",
                        label="Accepted challenger" if accepted else "Rejected challenger")
    for axis, label in zip(axes, ("Denial prevalence", "Overall AP", "Payer B AP", "PSI")):
        axis.set_ylabel(label)
        handles, labels = axis.get_legend_handles_labels()
        unique = dict(zip(labels, handles))
        axis.legend(unique.values(), unique.keys(), loc="best", fontsize=8)
    axes[-1].set_xlabel("Simulated as-of day")
    fig.suptitle("DenialGuard synthetic replay")
    fig.savefig(output / "replay.png", dpi=150)
    plt.close(fig)
