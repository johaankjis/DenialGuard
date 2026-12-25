import csv
import hashlib
import io
import json
import socket
import zipfile
from collections import Counter
from dataclasses import replace
from datetime import date

import pyarrow.parquet as pq
import pytest

from denialguard.data.validate import CLAIMS_SCHEMA, validate_claims
from denialguard.external import cms, fetch
from denialguard.external.cms import SOURCES, Source, process

PATIENT = "00013D2EFD8E45D1"
OTHER_PATIENT = "00016F745862898F"


def record(source, claim, segment="1", **values):
    row = dict.fromkeys(source.header, "")
    row.update(
        DESYNPUF_ID=PATIENT, CLM_ID=str(claim).zfill(15), SEGMENT=segment, PRVDR_NUM="2600GD",
        CLM_PMT_AMT="4321.00",
    )
    if segment == "1":
        row.update(CLM_FROM_DT="20100312", CLM_THRU_DT="20100313", ICD9_DGNS_CD_1="4019")
    row.update(values)
    return [row[name] for name in source.header]


def make_source(raw, template, records, *, header=None, member=None, published=None) -> Source:
    text = io.StringIO()
    writer = csv.writer(text)
    writer.writerow(header or template.header)
    writer.writerows(records)
    path = raw / template.archive.filename
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr(member or template.member, text.getvalue())
    content = path.read_bytes()
    return replace(
        template,
        archive=replace(
            template.archive, size=len(content), sha256=hashlib.sha256(content).hexdigest()
        ),
        published_records=len(records) if published is None else published,
    )


@pytest.fixture
def raw(tmp_path):
    directory = tmp_path / "raw"
    directory.mkdir()
    return directory


@pytest.fixture
def sources(raw):
    inpatient, outpatient = SOURCES
    return (
        make_source(raw, inpatient, [
            record(inpatient, 1, "2", PRVDR_NUM="9999ZZ", HCPCS_CD_1="99999"),
            record(inpatient, 1, ICD9_PRCDR_CD_1="8154", ICD9_PRCDR_CD_2="4019",
                   CLM_ADMSN_DT="20100312", CLM_DRG_CD="217"),
            record(inpatient, 2, ICD9_DGNS_CD_1="", ICD9_DGNS_CD_2="486"),
        ]),
        make_source(raw, outpatient, [
            record(outpatient, 1, DESYNPUF_ID=OTHER_PATIENT, ICD9_DGNS_CD_1="V5841",
                   HCPCS_CD_1="85610", HCPCS_CD_3="84153"),
            record(outpatient, 7, "2", ICD9_DGNS_CD_1="OTHER"),
            record(outpatient, 8, ICD9_DGNS_CD_1="OTHER"),
        ]),
    )


def leftovers(directory):
    return sorted(path.name for path in directory.iterdir())


def test_process_offline_keeps_claim_grain_and_leaves_unsupported_fields_null(
    raw, sources, tmp_path, monkeypatch
):
    def no_network(*args, **kwargs):
        raise AssertionError("process must not use the network")

    monkeypatch.setattr(socket, "socket", no_network)
    output = tmp_path / "out"
    manifest = process(raw, output, sources=sources)

    claims = pq.read_table(output / "claims.parquet")
    assert claims.schema.equals(cms.EXTERNAL_CLAIMS_SCHEMA)
    prefix = "cms-desynpuf-1.0:s01:"
    rows = {row["claim_id"].removeprefix(prefix): row for row in claims.to_pylist()}
    assert list(rows) == [
        f"{kind}:{number:015d}"
        for kind, number in [("inpatient", 1), ("inpatient", 2), ("outpatient", 1),
                             ("outpatient", 8), ("outpatient", 7)]
    ]
    assert all(row[name] is None for row in rows.values() for name in cms.ABSENT_FIELDS)

    merged = rows["inpatient:000000000000001"]
    assert merged["provider_id"] == "2600GD"
    assert merged["service_date"] == date(2010, 3, 12)
    assert (merged["procedure_group"], merged["diagnosis_group"]) == (
        "musculoskeletal", "circulatory"
    )
    assert rows["inpatient:000000000000002"]["diagnosis_group"] is None
    assert rows["outpatient:000000000000001"]["diagnosis_group"] == "supplementary_factors"
    assert rows["outpatient:000000000000008"]["diagnosis_group"] is None
    header_less = rows["outpatient:000000000000007"]
    assert header_less["service_date"] is None and header_less["diagnosis_group"] is None

    segments = pq.read_table(output / "segments.parquet").to_pylist()
    assert [row["source_record"] for row in segments] == [1, 2, 3, 1, 2, 3]
    assert [row["hcpcs_code_count"] for row in segments] == [1, 0, 0, 2, 0, 0]
    assert segments[2]["diagnosis_codes"][:3] == [None, "486", None]

    counts = manifest["sources"]["inpatient"]["counts"]
    assert (counts["records"], counts["claims"], counts["two_segment_claims"]) == (3, 2, 1)
    assert counts["segment_provider_mismatches"] == 1
    assert manifest["sources"]["outpatient"]["counts"]["segment_2_only_claims"] == 1
    assert manifest["sources"]["outpatient"]["counts"]["unmapped_diagnosis"] == 1
    assert manifest["labeled"] is False
    assert manifest["resources"]["peak_process_rss_bytes"] > 0
    for name, details in manifest["files"].items():
        assert details["sha256"] == hashlib.sha256((output / name).read_bytes()).hexdigest()
    assert json.loads((output / "manifest.json").read_text()) == manifest
    assert leftovers(tmp_path) == ["out", "raw"]


def test_same_archives_give_identical_parquet(raw, sources, tmp_path):
    first = process(raw, tmp_path / "a", sources=sources)
    second = process(raw, tmp_path / "b", sources=sources)
    assert first["files"] == second["files"]


def test_every_source_column_is_mapped_or_excluded_and_payments_stay_out():
    assert list(cms.FIELD_MAPPING) == CLAIMS_SCHEMA.names == cms.EXTERNAL_CLAIMS_SCHEMA.names
    assert cms.EXTERNAL_CLAIMS_SCHEMA.types == CLAIMS_SCHEMA.types
    assert {name for name, entry in cms.FIELD_MAPPING.items() if entry[0] == "absent"} == set(
        cms.ABSENT_FIELDS
    )
    excluded = {name for names in cms.EXCLUDED_COLUMNS.values() for name in names}
    used = {
        "DESYNPUF_ID", "CLM_ID", "SEGMENT", "CLM_FROM_DT", "CLM_THRU_DT", "PRVDR_NUM",
        "CLM_ADMSN_DT", "ADMTNG_ICD9_DGNS_CD", "ICD9_PRCDR_CD_1", *cms.DIAGNOSES,
    }
    columns = set(cms.INPATIENT_HEADER) | set(cms.OUTPATIENT_HEADER)
    assert len(cms.INPATIENT_HEADER) == 81 and len(cms.OUTPATIENT_HEADER) == 76
    assert columns - set(cms.HCPCS) == used | (excluded - {"HCPCS_CD_1..HCPCS_CD_45"})
    assert not used & excluded
    assert not [name for name in cms.SEGMENTS_SCHEMA.names if "amt" in name or "amount" in name]


def test_accepted_validator_rejects_external_claims(raw, sources, tmp_path):
    process(raw, tmp_path / "out", sources=sources)
    claims = pq.read_table(tmp_path / "out" / "claims.parquet")
    with pytest.raises(ValueError, match="schema does not match"):
        validate_claims(claims, start_date=date(2008, 1, 1), simulation_days=1, expected_count=5)


@pytest.mark.parametrize(
    ("values", "message"),
    [
        ({"CLM_ID": "12"}, "invalid CLM_ID"),
        ({"SEGMENT": "3"}, "SEGMENT must be"),
        ({"DESYNPUF_ID": "someone"}, "invalid beneficiary"),
        ({"PRVDR_NUM": ""}, "invalid beneficiary or provider"),
        ({"CLM_FROM_DT": ""}, "requires both statement dates"),
        ({"CLM_FROM_DT": "2010-3-1"}, "YYYYMMDD"),
        ({"CLM_FROM_DT": "20100230"}, "record 1"),
        ({"CLM_FROM_DT": "19990101"}, "release period"),
        ({"CLM_THRU_DT": "20100311"}, "ends before"),
    ],
)
def test_invalid_records_fail_with_their_position(values, message):
    source = SOURCES[0]
    rows = iter([record(source, 1, **values)])
    with pytest.raises(ValueError, match=message) as error:
        list(cms.normalize(rows, source, Counter()))
    assert "record 1" in str(error.value)


@pytest.mark.parametrize(
    ("records", "message"),
    [
        ([(1, "1", {}), (1, "1", {})], "repeated"),
        ([(1, "2", {}), (1, "2", {})], "repeated"),
        ([(1, "1", {}), (1, "2", {})], "out-of-order"),
        ([(1, "2", {}), (1, "1", {"DESYNPUF_ID": OTHER_PATIENT})], "differ in patient"),
    ],
)
def test_conflicting_segments_fail(records, message):
    source = SOURCES[1]
    rows = iter([record(source, claim, segment, **values) for claim, segment, values in records])
    with pytest.raises(ValueError, match=message):
        list(cms.normalize(rows, source, Counter()))


def test_short_record_fails():
    with pytest.raises(ValueError, match="expected 81 fields, found 3"):
        list(cms.normalize(iter([["a", "b", "c"]]), SOURCES[0], Counter()))


def test_failed_processing_publishes_nothing(raw, sources, tmp_path):
    bad = make_source(raw, SOURCES[1], [record(SOURCES[1], 1)], published=2)
    with pytest.raises(ValueError, match="expected the published 2"):
        process(raw, tmp_path / "out", sources=(sources[0], bad))
    assert leftovers(tmp_path) == ["raw"]


def test_existing_output_is_preserved(raw, sources, tmp_path):
    output = tmp_path / "out"
    output.mkdir()
    (output / "keep").write_text("mine")
    with pytest.raises(ValueError, match="already exists"):
        process(raw, output, sources=sources)
    assert leftovers(output) == ["keep"]


def test_altered_archive_is_rejected(raw, sources, tmp_path):
    path = raw / sources[0].archive.filename
    content = bytearray(path.read_bytes())
    content[40] ^= 1
    path.write_bytes(content)
    with pytest.raises(ValueError, match="SHA-256"):
        process(raw, tmp_path / "out", sources=sources)
    assert leftovers(tmp_path) == ["raw"]


@pytest.mark.parametrize(
    ("options", "message"),
    [
        ({"member": "../escape.csv"}, "must contain only"),
        ({"header": ("CLM_ID",)}, "documented layout"),
    ],
)
def test_unexpected_archive_content_is_rejected(raw, options, message):
    template = SOURCES[0]
    source = make_source(raw, template, [record(template, 1)], **options)
    with pytest.raises(ValueError, match=message):
        list(cms.read_records(raw / source.archive.filename, source))


def test_size_limits_stop_processing(raw, sources, tmp_path, monkeypatch):
    with monkeypatch.context() as patch:
        patch.setattr(cms, "MAX_MEMBER_BYTES", 10)
        with pytest.raises(ValueError, match="uncompressed bytes"):
            process(raw, tmp_path / "out", sources=sources)
    monkeypatch.setattr(cms, "MAX_STAGING_BYTES", 100)
    with pytest.raises(ValueError, match="Local staging"):
        process(raw, tmp_path / "out", sources=sources)
    assert leftovers(tmp_path) == ["raw"]


@pytest.mark.parametrize(
    ("code", "group"),
    [("0066", "procedures_nec"), ("8154", "musculoskeletal"), ("9904", "miscellaneous"),
     ("", None), ("85610", None), ("V501", None)],
)
def test_procedure_groups(code, group):
    assert cms.procedure_group(code) == group


@pytest.mark.parametrize(
    ("code", "group"),
    [("0389", "infectious_parasitic"), ("4019", "circulatory"), ("99931", "injury_poisoning"),
     ("V5841", "supplementary_factors"), ("E9330", "external_causes"), ("OTHER", None),
     ("", None), ("000", None)],
)
def test_diagnosis_groups(code, group):
    assert cms.diagnosis_group(code) == group


class Response(io.BytesIO):
    def __init__(self, content, **headers):
        super().__init__(content)
        self.headers = headers


def archive_for(content, **changes):
    archive = replace(
        SOURCES[0].archive, size=len(content), sha256=hashlib.sha256(content).hexdigest()
    )
    return replace(archive, **changes)


def test_fetch_verifies_then_reuses_the_retained_copy(tmp_path):
    content = b"archive bytes"
    source = replace(SOURCES[0], archive=archive_for(content))
    opened = []

    def download(archive, directory, *, host):
        def open_url(url, host, timeout):
            opened.append(url)
            return Response(content, **{"Content-Length": str(len(content))})

        return fetch.download(archive, directory, host=host, open_url=open_url)

    first = cms.fetch(tmp_path, sources=(source,), download_archive=download)
    second = cms.fetch(tmp_path, sources=(source,), download_archive=download)
    assert first == second and opened == [source.archive.url]
    assert first[source.archive.filename]["status"] == "downloaded"
    assert leftovers(tmp_path) == [source.archive.filename, cms.RECEIPT_NAME]


@pytest.mark.parametrize(
    ("served", "headers", "message"),
    [
        (b"archive bytez", {}, "SHA-256"),
        (b"archive", {}, "has 7 bytes"),
        (b"archive bytes and more", {}, "exceeds"),
        (b"archive bytes", {"Content-Length": "999"}, "declares 999"),
    ],
)
def test_download_rejects_unexpected_bytes_and_cleans_up(tmp_path, served, headers, message):
    with pytest.raises(ValueError, match=message):
        fetch.download(
            archive_for(b"archive bytes"), tmp_path, host=cms.HOST,
            open_url=lambda *args: Response(served, **headers),
        )
    assert leftovers(tmp_path) == []


@pytest.mark.parametrize(
    "url", ["http://www.cms.gov/a.zip", "https://example.com/a.zip", "https://www.cms.gov:8443/a"]
)
def test_download_and_redirects_stay_on_the_official_https_host(tmp_path, url):
    with pytest.raises(ValueError, match="Refusing"):
        fetch.download(archive_for(b"x", url=url), tmp_path, host=cms.HOST, open_url=None)
    with pytest.raises(ValueError, match="Refusing"):
        fetch._SameHostRedirects(cms.HOST).redirect_request(None, None, 302, "", {}, url)


def test_cli_reports_errors_without_output(tmp_path, capsys):
    with pytest.raises(SystemExit):
        cms.main(["process", "--raw-dir", str(tmp_path), "--output-dir", str(tmp_path / "out")])
    assert "No such file" in capsys.readouterr().err
    assert leftovers(tmp_path) == []
