import io
import json
import uuid

import pandas as pd
import pytest

from denialguard.external import denialiq_audit as audit


class Response(io.BytesIO):
    def __init__(self, content, status=206, content_range=None):
        super().__init__(content)
        self.status = status
        self.headers = {"Content-Range": content_range}
        self.reads = 0

    def read(self, size=-1):
        self.reads += 1
        return super().read(size)


def test_read_range_requests_only_the_planned_bytes():
    seen = []

    def open_request(request):
        seen.append(request)
        return Response(b"abcd", content_range="bytes 10-13/100")

    assert audit.read_range("f.csv", 10, 4, 100, open_request=open_request) == b"abcd"
    assert seen[0].get_header("Range") == "bytes=10-13"


@pytest.mark.parametrize(
    ("response", "message"),
    [
        (Response(b"abcd", status=200), "ignored the range"),
        (Response(b"abcd", content_range="bytes 0-99/100"), "different range"),
        (Response(b"abcd", content_range="bytes 10-13/999"), "different range"),
        (Response(b"abcde", content_range="bytes 10-13/100"), "received 5"),
    ],
)
def test_read_range_refuses_full_or_unexpected_responses(response, message):
    with pytest.raises(ValueError, match=message):
        audit.read_range("f.csv", 10, 4, 100, open_request=lambda request: response)
    if "range" in message:
        assert response.reads == 0  # the body was never read


@pytest.mark.parametrize(("start", "length"), [(0, 100), (98, 4), (-1, 4), (0, 0)])
def test_read_range_rejects_whole_file_and_out_of_bounds_requests(start, length):
    with pytest.raises(ValueError, match="proper part"):
        audit.read_range("f.csv", start, length, 100, open_request=None)


def test_redirects_stay_on_approved_hosts():
    with pytest.raises(ValueError, match="Refusing"):
        audit._ApprovedRedirects().redirect_request(
            None, None, 302, "", {}, "https://example.com/claims_main.csv"
        )


def test_planned_ranges_are_deterministic_disjoint_and_capped():
    starts = audit.plan_ranges(audit.CLAIMS_BYTES, audit.CLAIMS_RANGE_BYTES)
    assert starts == audit.plan_ranges(audit.CLAIMS_BYTES, audit.CLAIMS_RANGE_BYTES)
    assert len(starts) == audit.STRATA
    ends = [start + audit.CLAIMS_RANGE_BYTES for start in starts]
    assert all(end <= following for end, following in zip(ends, starts[1:]))
    assert ends[-1] <= audit.CLAIMS_BYTES
    planned = audit.STRATA * (audit.CLAIMS_RANGE_BYTES + audit.SPLIT_RANGE_BYTES)
    assert planned <= audit.MAX_TOTAL_BYTES < audit.CLAIMS_BYTES / 8


def test_parse_range_drops_cut_lines_and_rejects_bad_layout():
    row = f"{uuid.uuid4()},train,2.0"
    assert audit.parse_range(f"cut\n{row}\nal".encode(), audit.SPLIT_COLUMNS) == [row.split(",")]
    with pytest.raises(ValueError, match="layout"):
        audit.parse_range(b"cut\na,b\nal", audit.SPLIT_COLUMNS)


def test_row_limit(monkeypatch):
    monkeypatch.setattr(audit, "MAX_ROWS", 1)
    body = f"cut\n{uuid.uuid4()},train,2.0\ncut".encode()
    with pytest.raises(ValueError, match="exceeds 1 rows"):
        audit.sample_file("f", 1000, 10, audit.SPLIT_COLUMNS, read=lambda *args: body)


def test_summary_reports_aggregates_without_records():
    rows = []
    for index in range(40):
        denied = index % 4 == 0
        rows.append(dict.fromkeys(audit.CLAIMS_COLUMNS, "") | {
            "claim_id": str(uuid.UUID(int=index)),
            "claim_submission_date": f"202{index % 3}-01-{index % 28 + 1:02d}",
            "payer_type": "Plan", "cpt_code": "00000",
            "documentation_completeness": "0.3" if denied else "0.9",
            "claim_amount_usd": "10.0",
            "outcome": "denied" if denied else "paid",
            "denial_reason_code": "CO-1" if denied else "",
            "synthetic_flag": "True", "stratum": index // 10,
        })
    rows[1]["modifier"] = "someone@example.com"
    claims = pd.DataFrame(rows)
    split = pd.DataFrame({"claim_id": claims["claim_id"], "split": "train"})
    result = audit.summarize(claims, split)
    assert result["outcome"]["denied"] == {"rows": 10, "share": 0.25}
    leakage = result["leakage_diagnostics_paid_vs_denied"]
    assert leakage["auc_low_documentation_completeness"] == 1.0
    assert leakage["auc_claim_amount"] == 0.5
    assert result["publisher_split"]["joined_rows"] == 40
    assert result["privacy_scan"]["contact_pattern_matches"]["email"] == 1
    serialized = json.dumps(result)
    assert not any(value in serialized for value in ("example.com", "00000000-0000", '"00000"'))
