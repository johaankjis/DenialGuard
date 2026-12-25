"""Bounded, read-only, aggregate audit of the public DenialIQ claims file.

The audit reads fixed-size byte ranges into memory, computes sample-level aggregates
and discards the rows. It never requests a whole claims file, writes no records, and
trains nothing. See docs/external-claims.md.
"""

import argparse
import csv
import json
import random
import re
import urllib.request
from collections import Counter
from datetime import UTC, date, datetime
from pathlib import Path
from urllib.parse import urlsplit

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from denialguard.external.fetch import USER_AGENT

DATASET = "nudratabbas/denialiq-120k-medical-claims-x12-denial-codes"
VERSION = 2
PUBLISHER_ROWS = 120_000
CLAIMS_FILE, CLAIMS_BYTES = "claims_main.csv", 25_514_766
SPLIT_FILE, SPLIT_BYTES = "train_test_split.csv", 5_586_064
ALLOWED_HOSTS = {"www.kaggle.com", "storage.googleapis.com"}
STRATA = 16
CLAIMS_RANGE_BYTES = 128 * 1024
SPLIT_RANGE_BYTES = 32 * 1024
MAX_TOTAL_BYTES = 3 * 1024 * 1024
MAX_ROWS = 15_000
SEED = 42

CLAIMS_COLUMNS = (
    "claim_id", "claim_submission_date", "claim_year", "claim_quarter", "payer_type",
    "provider_specialty", "place_of_service_code", "place_of_service_desc", "cpt_code",
    "modifier", "primary_icd10_dx", "primary_icd10_desc", "secondary_icd10_dx",
    "secondary_dx_count", "prior_auth_required", "prior_auth_obtained", "prior_auth_number",
    "documentation_completeness", "claim_amount_usd", "outcome", "denial_reason_code",
    "denial_category", "dataset_version", "synthetic_flag", "generation_date",
)
SPLIT_COLUMNS = ("claim_id", "split", "dataset_version")
_UUID = re.compile(r"[0-9a-f]{8}(-[0-9a-f]{4}){3}-[0-9a-f]{12}")
_CONTACT_PATTERNS = {
    "email": r"[^@\s]+@[^@\s]+\.[a-z]{2,}",
    "us_ssn": r"\b\d{3}-\d{2}-\d{4}\b",
    "us_phone": r"\(?\b\d{3}\)?[-. ]\d{3}[-. ]\d{4}\b",
}


def _check_url(url: str) -> None:
    parts = urlsplit(url)
    if (
        parts.scheme != "https"
        or parts.hostname not in ALLOWED_HOSTS
        or parts.port not in (None, 443)
    ):
        raise ValueError("Refusing a URL outside the approved HTTPS hosts")


class _ApprovedRedirects(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        _check_url(newurl)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def _open(request: urllib.request.Request):
    return urllib.request.build_opener(_ApprovedRedirects).open(request, timeout=30)


def read_range(filename: str, start: int, length: int, total: int, *, open_request=_open) -> bytes:
    """Read one exact byte range, refusing a full response before reading its body."""
    if length < 1 or start < 0 or start + length > total or length >= total:
        raise ValueError("Range must be a proper part of the file")
    end = start + length - 1
    url = f"https://www.kaggle.com/api/v1/datasets/download/{DATASET}/{filename}"
    request = urllib.request.Request(
        f"{url}?datasetVersionNumber={VERSION}",
        headers={"User-Agent": USER_AGENT, "Range": f"bytes={start}-{end}"},
    )
    with open_request(request) as response:
        if response.status != 206:
            raise ValueError(f"Server ignored the range request (status {response.status})")
        if response.headers.get("Content-Range") != f"bytes {start}-{end}/{total}":
            raise ValueError("Server returned a different range or file size")
        body = response.read(length + 1)
    if len(body) != length:
        raise ValueError(f"Expected {length} bytes, received {len(body)}")
    return body


def plan_ranges(total: int, length: int, *, strata: int = STRATA, seed: int = SEED) -> list[int]:
    """Return one seeded random start offset inside each equal-width stratum of the file."""
    width = total // strata
    if length > width:
        raise ValueError("Ranges would overlap")
    generator = random.Random(seed)
    return [index * width + generator.randrange(width - length + 1) for index in range(strata)]


def parse_range(body: bytes, columns: tuple[str, ...]) -> list[list[str]]:
    """Drop the cut first and last lines, then require complete, well-formed rows."""
    lines = body.decode("utf-8", errors="replace").split("\n")[1:-1]
    rows = list(csv.reader(lines, strict=True))
    if any(len(row) != len(columns) or not _UUID.fullmatch(row[0]) for row in rows):
        raise ValueError("Unexpected row layout in the sampled range")
    return rows


def sample_file(filename, total, length, columns, *, read=read_range) -> pd.DataFrame:
    frames = []
    for stratum, start in enumerate(plan_ranges(total, length)):
        rows = parse_range(read(filename, start, length, total), columns)
        frames.append(pd.DataFrame(rows, columns=columns, dtype=str).assign(stratum=stratum))
    frame = pd.concat(frames, ignore_index=True)
    if len(frame) > MAX_ROWS:
        raise ValueError(f"Sample exceeds {MAX_ROWS} rows")
    return frame


def _auc(denied: pd.Series, score: pd.Series) -> float | None:
    known = score.notna()
    if denied[known].nunique() < 2:
        return None
    return round(float(roc_auc_score(denied[known], score[known])), 4)


def _rates(frame: pd.DataFrame, keys: list[str]) -> list[dict]:
    grouped = frame.groupby(keys)["denied"].agg(["size", "mean"]).reset_index()
    return [
        {
            **{key: str(row[key]) or "blank" for key in keys},
            "rows": int(row["size"]),
            "denied_share": round(float(row["mean"]), 4),
        }
        for row in grouped.to_dict("records")
    ]


def summarize(claims: pd.DataFrame, split: pd.DataFrame) -> dict:
    """Return sample-level aggregates. No identifiers, codes or rows are included."""
    dates = pd.to_datetime(claims["claim_submission_date"], format="%Y-%m-%d")
    score = pd.to_numeric(claims["documentation_completeness"], errors="coerce")
    amount = pd.to_numeric(claims["claim_amount_usd"], errors="coerce")
    outcome = claims["outcome"]
    resolved = claims.assign(
        denied=(outcome == "denied").astype(int), score=score, amount=amount, year=dates.dt.year
    )[outcome.isin(["paid", "denied"])]
    content = [name for name in CLAIMS_COLUMNS if name != "claim_id"]
    text = claims[[name for name in content if name != "prior_auth_number"]]
    by_year = pd.crosstab(dates.dt.year, outcome)
    joined = claims.assign(date=dates)[["claim_id", "date"]].merge(split, on="claim_id")
    reasons = (claims["denial_reason_code"] != "").groupby(outcome).sum()
    category_codes = claims[outcome == "denied"].groupby("denial_reason_code")["denial_category"]
    # Each range loses about one row's worth of bytes to its two cut lines.
    row_bytes = CLAIMS_RANGE_BYTES * STRATA / (len(claims) + STRATA)
    settled = outcome != "pending"

    return {
        "rows": {
            "sampled": len(claims),
            "publisher_reported_total": PUBLISHER_ROWS,
            "estimated_total_from_bytes_per_row": round(CLAIMS_BYTES / row_bytes),
        },
        "outcome": {
            name: {"rows": int(count), "share": round(count / len(claims), 4)}
            for name, count in outcome.value_counts().items()
        },
        "denied_share_range_across_strata": [
            round(float(bound), 4)
            for bound in (outcome == "denied").groupby(claims["stratum"]).mean().agg(["min", "max"])
        ],
        "duplicates_within_sample": {
            "repeated_claim_id": int(claims["claim_id"].duplicated().sum()),
            "repeated_content_ignoring_claim_id": int(claims.duplicated(content).sum()),
        },
        "temporal": {
            "min_submission_date": str(dates.min().date()),
            "max_submission_date": str(dates.max().date()),
            "file_is_sorted_by_date": bool(dates.is_monotonic_increasing),
            "date_correlation_with_file_position": round(
                float(np.corrcoef(np.arange(len(dates)), dates.map(date.toordinal))[0, 1]), 4
            ),
            "outcomes_by_year": {
                str(year): {name: int(value) for name, value in row.items()}
                for year, row in by_year.to_dict("index").items()
            },
            "generation_dates": sorted(claims["generation_date"].unique()),
        },
        "publisher_split": {
            "joined_rows": len(joined),
            "date_range": {
                name: [str(group.min().date()), str(group.max().date())]
                for name, group in joined.groupby("split")["date"]
            },
        },
        "leakage_diagnostics_paid_vs_denied": {
            "rows": len(resolved),
            "auc_low_documentation_completeness": _auc(resolved["denied"], -resolved["score"]),
            "auc_low_documentation_completeness_vs_paid_and_partial": _auc(
                (outcome[settled] == "denied").astype(int), -score[settled]
            ),
            "auc_claim_amount": _auc(resolved["denied"], resolved["amount"]),
            "auc_submission_date": _auc(
                resolved["denied"], dates[resolved.index].map(date.toordinal)
            ),
            "documentation_completeness_range": {
                name: [float(group.min()), float(group.max())]
                for name, group in score.groupby(outcome)
            },
            "authorization": _rates(resolved, ["prior_auth_required", "prior_auth_obtained"]),
            "payer_type": _rates(resolved, ["payer_type"]),
        },
        "label_consistency": {
            "denial_reason_present_by_outcome": {
                name: int(value) for name, value in reasons.items()
            },
            "reason_codes_in_denied_rows": int(category_codes.ngroups),
            "reason_codes_with_multiple_categories": int((category_codes.nunique() > 1).sum()),
        },
        "blank_values": {
            name: int(count) for name, count in claims[content].eq("").sum().items() if count
        },
        "privacy_scan": {
            "synthetic_flag_values": dict(Counter(claims["synthetic_flag"])),
            "contact_pattern_matches": {
                name: int(
                    text.apply(lambda column, p=pattern: column.str.contains(p, case=False))
                    .to_numpy().sum()
                )
                for name, pattern in _CONTACT_PATTERNS.items()
            },
        },
    }


def audit() -> dict:
    planned = STRATA * (CLAIMS_RANGE_BYTES + SPLIT_RANGE_BYTES)
    if planned > MAX_TOTAL_BYTES:
        raise ValueError("Planned ranges exceed the byte limit")
    claims = sample_file(CLAIMS_FILE, CLAIMS_BYTES, CLAIMS_RANGE_BYTES, CLAIMS_COLUMNS)
    split = sample_file(SPLIT_FILE, SPLIT_BYTES, SPLIT_RANGE_BYTES, SPLIT_COLUMNS)
    return {
        "dataset": DATASET,
        "dataset_version": VERSION,
        "audited_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "scope": "Sample-level aggregates. Not whole-file statistics.",
        "sampling": {
            "method": "one seeded random byte range per equal-width file stratum; "
            "cut first and last lines dropped",
            "seed": SEED,
            "strata": STRATA,
            "bytes_read": planned,
            "claims_bytes_read": STRATA * CLAIMS_RANGE_BYTES,
            "claims_file_bytes": CLAIMS_BYTES,
            "byte_limit": MAX_TOTAL_BYTES,
            "row_limit": MAX_ROWS,
        },
        "results": summarize(claims, split.drop(columns=["stratum", "dataset_version"])),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m denialguard.external.denialiq_audit")
    parser.add_argument("--output", type=Path, required=True, help="Aggregate JSON report")
    args = parser.parse_args(argv)
    try:
        report = audit()
        content = json.dumps(report, indent=2, allow_nan=False) + "\n"
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(content, encoding="utf-8")
    except (OSError, ValueError, csv.Error) as error:
        parser.error(str(error))
    print(content, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
