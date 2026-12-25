"""Ingest CMS DE-SynPUF 1.0 Sample 1 institutional claims, unlabeled and separate.

`fetch` is the only command that uses the network. `process` rebuilds everything
offline from the retained archives. See docs/external-claims.md.
"""

import argparse
import csv
import json
import platform
import re
import resource
import shutil
import sys
import time
import zipfile
from collections import Counter
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, date, datetime
from functools import lru_cache
from io import TextIOWrapper
from pathlib import Path
from tempfile import TemporaryDirectory

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from denialguard.data.validate import CLAIMS_SCHEMA
from denialguard.external.fetch import Archive, download, file_sha256, verify_archive

INGESTION_VERSION = "1.0"
DATASET = "CMS 2008-2010 Data Entrepreneurs' Synthetic Public Use File (DE-SynPUF)"
RELEASE = "DE 1.0"
SAMPLE = 1
HOST = "www.cms.gov"
LANDING_PAGE = (
    f"https://{HOST}/data-research/statistics-trends-and-reports/"
    "medicare-claims-synthetic-public-use-files/"
    "cms-2008-2010-data-entrepreneurs-synthetic-public-use-file-de-synpuf"
)
_DOWNLOADS = (
    f"https://{HOST}/research-statistics-data-and-systems/"
    "downloadable-public-use-files/synpufs/downloads"
)

MAX_STAGING_BYTES = 1_000_000_000
MAX_MEMBER_BYTES = 200_000_000
BATCH_ROWS = 20_000
RECEIPT_NAME = "fetch-receipt.json"
PAYER_ID = "MEDICARE"


@dataclass(frozen=True)
class Source:
    """A pinned archive with its documented layout and published record count."""

    archive: Archive
    member: str
    published_records: int
    header: tuple[str, ...]


def _numbered(prefix: str, count: int) -> tuple[str, ...]:
    return tuple(f"{prefix}_{index}" for index in range(1, count + 1))


DIAGNOSES = _numbered("ICD9_DGNS_CD", 10)
PROCEDURES = _numbered("ICD9_PRCDR_CD", 6)
HCPCS = _numbered("HCPCS_CD", 45)
_LEADING = (
    "DESYNPUF_ID", "CLM_ID", "SEGMENT", "CLM_FROM_DT", "CLM_THRU_DT", "PRVDR_NUM",
    "CLM_PMT_AMT", "NCH_PRMRY_PYR_CLM_PD_AMT", "AT_PHYSN_NPI", "OP_PHYSN_NPI", "OT_PHYSN_NPI",
)
INPATIENT_HEADER = (
    *_LEADING, "CLM_ADMSN_DT", "ADMTNG_ICD9_DGNS_CD", "CLM_PASS_THRU_PER_DIEM_AMT",
    "NCH_BENE_IP_DDCTBL_AMT", "NCH_BENE_PTA_COINSRNC_LBLTY_AM",
    "NCH_BENE_BLOOD_DDCTBL_LBLTY_AM", "CLM_UTLZTN_DAY_CNT", "NCH_BENE_DSCHRG_DT", "CLM_DRG_CD",
    *DIAGNOSES, *PROCEDURES, *HCPCS,
)
OUTPATIENT_HEADER = (
    *_LEADING, "NCH_BENE_BLOOD_DDCTBL_LBLTY_AM", *DIAGNOSES, *PROCEDURES,
    "NCH_BENE_PTB_DDCTBL_AMT", "NCH_BENE_PTB_COINSRNC_AMT", "ADMTNG_ICD9_DGNS_CD", *HCPCS,
)

SOURCES = (
    Source(
        Archive(
            claim_type="inpatient",
            url=f"{_DOWNLOADS}/de1_0_2008_to_2010_inpatient_claims_sample_1.zip",
            filename="de1_0_2008_to_2010_inpatient_claims_sample_1.zip",
            size=4_162_147,
            sha256="ac25124184d22863aff538607097d2d0c880d19f7d58f882f9d31129c492d893",
        ),
        member="DE1_0_2008_to_2010_Inpatient_Claims_Sample_1.csv",
        published_records=66_773,
        header=INPATIENT_HEADER,
    ),
    Source(
        Archive(
            claim_type="outpatient",
            url=f"{_DOWNLOADS}/de1_0_2008_to_2010_outpatient_claims_sample_1.zip",
            filename="de1_0_2008_to_2010_outpatient_claims_sample_1.zip",
            size=34_456_300,
            sha256="7c94a94c8c676511d0bbea2dae3e6511980bdb8e44003285a0619a7ef38f9495",
        ),
        member="DE1_0_2008_to_2010_Outpatient_Claims_Sample_1.csv",
        published_records=790_790,
        header=OUTPATIENT_HEADER,
    ),
)

# Same names, order and types as the accepted claims contract. Only fields this source
# always supplies stay required, so an absent value is null and never a default.
_REQUIRED = {"claim_id", "patient_id", "provider_id", "payer_id", "place_of_service"}
ABSENT_FIELDS = (
    "billed_amount", "submitted_date", "adjudicated_date", "auth_on_file",
    "missing_field_count", "possible_duplicate", "denied", "denial_reason",
)
_METADATA = {"dataset": "cms-de-synpuf-1.0-sample-1", "labeled": "false"}
EXTERNAL_CLAIMS_SCHEMA = pa.schema(
    [field.with_nullable(field.name not in _REQUIRED) for field in CLAIMS_SCHEMA],
    metadata=_METADATA,
)
SEGMENTS_SCHEMA = pa.schema(
    [
        pa.field("claim_id", pa.string(), nullable=False),
        pa.field("claim_type", pa.dictionary(pa.int32(), pa.string()), nullable=False),
        pa.field("segment", pa.int8(), nullable=False),
        pa.field("source_record", pa.int32(), nullable=False),
        pa.field("patient_id", pa.string(), nullable=False),
        pa.field("provider_id", pa.string(), nullable=False),
        pa.field("claim_from_date", pa.date32()),
        pa.field("claim_through_date", pa.date32()),
        pa.field("admission_date", pa.date32()),
        pa.field("admitting_diagnosis_code", pa.string()),
        pa.field("diagnosis_codes", pa.list_(pa.string()), nullable=False),
        pa.field("principal_procedure_code", pa.string()),
        pa.field("hcpcs_code_count", pa.int8(), nullable=False),
    ],
    metadata=_METADATA,
)

FIELD_MAPPING = {
    "claim_id": ("derived", "CLM_ID", "Namespaced by release, sample and claim file."),
    "patient_id": ("native", "DESYNPUF_ID", "Synthetic beneficiary key. Join key only."),
    "provider_id": (
        "native", "PRVDR_NUM",
        "Randomized institution code from the segment 1 record. Not a real provider number.",
    ),
    "payer_id": (
        "constant", None,
        "Medicare, from release provenance. The files contain no payer column.",
    ),
    "procedure_group": (
        "derived", "ICD9_PRCDR_CD_1",
        "ICD-9-CM Volume 3 chapter of the principal procedure. Slots 2-6 mix in diagnosis "
        "codes and are ignored. HCPCS codes are not mapped, so outpatient is mostly null.",
    ),
    "diagnosis_group": (
        "derived", "ICD9_DGNS_CD_1",
        "ICD-9-CM chapter. Null when blank or coarsened by CMS to OTHER.",
    ),
    "place_of_service": (
        "derived", None, "Claim file type. This is not a CMS place-of-service code.",
    ),
    "billed_amount": (
        "absent", None, "No provider charge is released. Payment amounts are not a substitute.",
    ),
    "service_date": (
        "native", "CLM_FROM_DT",
        "Statement-from date, perturbed by CMS. Null for claims with only a segment 2 record.",
    ),
    "submitted_date": ("absent", None, "No submission or receipt date is released."),
    "adjudicated_date": ("absent", None, "No adjudication or processing date is released."),
    "auth_on_file": ("absent", None, "No authorization field is released."),
    "missing_field_count": (
        "absent", None, "Blanks reflect CMS suppression, not submission-time completeness.",
    ),
    "possible_duplicate": (
        "absent", None, "Undefined without submission order and a complete procedure key.",
    ),
    "denied": ("absent", None, "No claim-level denial outcome is released."),
    "denial_reason": ("absent", None, "No denial or adjustment reason is released."),
}
EXCLUDED_COLUMNS = {
    "payment_and_liability": [
        "CLM_PMT_AMT", "NCH_PRMRY_PYR_CLM_PD_AMT", "CLM_PASS_THRU_PER_DIEM_AMT",
        "NCH_BENE_IP_DDCTBL_AMT", "NCH_BENE_PTA_COINSRNC_LBLTY_AM",
        "NCH_BENE_BLOOD_DDCTBL_LBLTY_AM", "NCH_BENE_PTB_DDCTBL_AMT", "NCH_BENE_PTB_COINSRNC_AMT",
    ],
    "claim_processing_or_after_admission": [
        "CLM_UTLZTN_DAY_CNT", "CLM_DRG_CD", "NCH_BENE_DSCHRG_DT",
    ],
    "physician_identifiers": ["AT_PHYSN_NPI", "OP_PHYSN_NPI", "OT_PHYSN_NPI"],
    "contaminated_with_diagnosis_codes": list(PROCEDURES[1:]),
    "licensed_code_values_counted_only": ["HCPCS_CD_1..HCPCS_CD_45"],
}
TERMS = {
    "permission": [
        {
            "quote": "a set of free downloadable files",
            "source": f"https://{HOST}/files/document/de-10-frequently-asked-questions.pdf",
        },
        {
            "quote": "The DE-SynPUF was created with the goal of providing a realistic set of "
            "claims data in the public domain",
            "source": LANDING_PAGE,
        },
        {
            "quote": "allow data entrepreneurs to develop and create software and applications "
            "that may eventually be applied to actual CMS claims data",
            "source": LANDING_PAGE,
        },
    ],
    "limits": [
        {
            "quote": "Analytic inferences to the Medicare population should not be made when "
            "using the DE-SynPUF.",
            "source": f"https://{HOST}/files/document/de-10-codebook.pdf-0",
        },
        {
            "quote": "CPT–4 codes including both long and short descriptions shall be used in "
            "accordance with the CMS/AMA agreement. Any other use violates the AMA copyright.",
            "source": f"https://{HOST}/files/document/de-10-codebook.pdf-0",
        },
    ],
}

_PROCEDURE_CHAPTERS = (
    (0, "procedures_nec"), (5, "nervous"), (7, "endocrine"), (16, "eye"),
    (17, "other_diagnostic_therapeutic"), (20, "ear"), (29, "nose_mouth_pharynx"),
    (34, "respiratory"), (39, "cardiovascular"), (41, "hemic_lymphatic"), (54, "digestive"),
    (59, "urinary"), (64, "male_genital"), (71, "female_genital"), (75, "obstetrical"),
    (84, "musculoskeletal"), (86, "integumentary"), (99, "miscellaneous"),
)
_DIAGNOSIS_CHAPTERS = (
    (139, "infectious_parasitic"), (239, "neoplasms"), (279, "endocrine_metabolic"),
    (289, "blood"), (319, "mental"), (389, "nervous_sense"), (459, "circulatory"),
    (519, "respiratory"), (579, "digestive"), (629, "genitourinary"), (679, "pregnancy"),
    (709, "skin"), (739, "musculoskeletal"), (759, "congenital"), (779, "perinatal"),
    (799, "symptoms_ill_defined"), (999, "injury_poisoning"),
)
_PROCEDURE_CODE = re.compile(r"[0-9]{3,4}")
_DIAGNOSIS_CODE = re.compile(r"[0-9]{3,5}|V[0-9]{2,4}|E[0-9]{3,4}")
_CLAIM_ID = re.compile(r"[0-9]{15}")
_PATIENT_ID = re.compile(r"[0-9A-F]{16}")
_PROVIDER_ID = re.compile(r"[0-9A-Z]{6}")
_DATE = re.compile(r"[0-9]{8}")


def _chapter(number: int, chapters: tuple) -> str:
    return next(name for last, name in chapters if number <= last)


@lru_cache(maxsize=20_000)
def procedure_group(code: str) -> str | None:
    """Return the ICD-9-CM Volume 3 chapter, or None for a blank or unsupported code."""
    if not _PROCEDURE_CODE.fullmatch(code):
        return None
    return _chapter(int(code[:2]), _PROCEDURE_CHAPTERS)


@lru_cache(maxsize=20_000)
def diagnosis_group(code: str) -> str | None:
    """Return the ICD-9-CM diagnosis chapter, or None for a blank or unsupported code."""
    if not _DIAGNOSIS_CODE.fullmatch(code) or code == "000":
        return None
    if code[0] == "V":
        return "supplementary_factors"
    if code[0] == "E":
        return "external_causes"
    return _chapter(int(code[:3]), _DIAGNOSIS_CHAPTERS)


@lru_cache(maxsize=20_000)
def _parse_date(value: str) -> date | None:
    if not value:
        return None
    if not _DATE.fullmatch(value):
        raise ValueError("expected a YYYYMMDD date")
    parsed = date(int(value[:4]), int(value[4:6]), int(value[6:]))
    if not 2007 <= parsed.year <= 2010:
        raise ValueError("date outside the release period")
    return parsed


def read_records(path: Path, source: Source) -> Iterator[list[str]]:
    """Stream CSV records from the single expected member without extracting it."""
    with zipfile.ZipFile(path) as archive:
        members = archive.infolist()
        if [member.filename for member in members] != [source.member]:
            raise ValueError(f"{path.name} must contain only {source.member}")
        # ZipExtFile stops at the declared size and checks the CRC there.
        if members[0].file_size > MAX_MEMBER_BYTES:
            raise ValueError(f"{source.member} exceeds {MAX_MEMBER_BYTES} uncompressed bytes")
        with (
            archive.open(members[0]) as binary,
            TextIOWrapper(binary, encoding="ascii", newline="") as text,
        ):
            reader = csv.reader(text, strict=True)
            if tuple(next(reader, ())) != source.header:
                raise ValueError(f"{source.member} header does not match the documented layout")
            yield from reader


def _claim(claim_id: str, claim_type: str, record: dict, *, header: bool) -> dict:
    """Build one claim row. Only a segment 1 record supplies header-level clinical fields."""
    claim = dict.fromkeys(EXTERNAL_CLAIMS_SCHEMA.names)
    claim.update(
        claim_id=claim_id,
        patient_id=record["patient_id"],
        provider_id=record["provider_id"],
        payer_id=PAYER_ID,
        place_of_service=claim_type,
    )
    if header:
        claim.update(
            procedure_group=procedure_group(record["procedure"]),
            diagnosis_group=diagnosis_group(record["diagnosis"]),
            service_date=record["from_date"],
        )
    return claim


def normalize(
    records: Iterator[list[str]], source: Source, stats: Counter
) -> Iterator[tuple[str, dict]]:
    """Yield ("segment", row) per source record and ("claim", row) per distinct CLM_ID.

    Segment 2 records carry no dates and precede their segment 1 record. They wait in a
    small dict until it arrives, and any left at the end become header-less claims.
    """
    claim_type = source.archive.claim_type
    prefix = f"cms-desynpuf-1.0:s{SAMPLE:02d}:{claim_type}:"
    index = {name: position for position, name in enumerate(source.header)}
    first_dx, last_dx = index[DIAGNOSES[0]], index[DIAGNOSES[-1]] + 1
    first_hcpcs, last_hcpcs = index[HCPCS[0]], index[HCPCS[-1]] + 1
    admission = index.get("CLM_ADMSN_DT")
    continuations: dict[str, dict] = {}
    headers: set[int] = set()
    unmatched: set[str] = set()

    for number, row in enumerate(records, start=1):
        try:
            if len(row) != len(source.header):
                raise ValueError(f"expected {len(source.header)} fields, found {len(row)}")
            native_id = row[index["CLM_ID"]]
            segment = row[index["SEGMENT"]]
            patient, provider = row[index["DESYNPUF_ID"]], row[index["PRVDR_NUM"]]
            if not _CLAIM_ID.fullmatch(native_id):
                raise ValueError("invalid CLM_ID")
            if not _PATIENT_ID.fullmatch(patient) or not _PROVIDER_ID.fullmatch(provider):
                raise ValueError("invalid beneficiary or provider key")
            from_date = _parse_date(row[index["CLM_FROM_DT"]])
            through_date = _parse_date(row[index["CLM_THRU_DT"]])
            admission_date = None if admission is None else _parse_date(row[admission])
            if segment not in ("1", "2"):
                raise ValueError("SEGMENT must be 1 or 2")
            if segment == "1" and (from_date is None or through_date is None):
                raise ValueError("segment 1 requires both statement dates")
            if from_date and through_date and through_date < from_date:
                raise ValueError("statement ends before it starts")
            if int(native_id) in headers or (segment == "2" and native_id in continuations):
                # A segment 2 after its segment 1 would also land here: the release never does it.
                raise ValueError("repeated or out-of-order CLM_ID and SEGMENT")
        except ValueError as error:
            raise ValueError(f"{source.member} record {number}: {error}") from error

        claim_id = prefix + native_id
        record = {
            "patient_id": patient,
            "provider_id": provider,
            "from_date": from_date,
            "diagnosis": row[first_dx],
            "procedure": row[index["ICD9_PRCDR_CD_1"]],
        }
        stats["records"] += 1
        yield "segment", {
            "claim_id": claim_id,
            "claim_type": claim_type,
            "segment": int(segment),
            "source_record": number,
            "patient_id": patient,
            "provider_id": provider,
            "claim_from_date": from_date,
            "claim_through_date": through_date,
            "admission_date": admission_date,
            "admitting_diagnosis_code": row[index["ADMTNG_ICD9_DGNS_CD"]] or None,
            # Positions matter: a null first item means no primary diagnosis was released.
            "diagnosis_codes": [code or None for code in row[first_dx:last_dx]],
            "principal_procedure_code": record["procedure"] or None,
            "hcpcs_code_count": sum(map(bool, row[first_hcpcs:last_hcpcs])),
        }
        if segment == "2":
            stats["segment_2_records"] += 1
            continuations[native_id] = record
            unmatched.add(native_id)
            continue

        headers.add(int(native_id))
        continuation = continuations.get(native_id)
        if continuation:
            unmatched.discard(native_id)
            stats["two_segment_claims"] += 1
            stats["segment_provider_mismatches"] += continuation["provider_id"] != provider
            if continuation["patient_id"] != patient:
                raise ValueError(f"{source.member} record {number}: segments differ in patient")
        claim = _claim(claim_id, claim_type, record, header=True)
        for name, code in (("procedure", record["procedure"]), ("diagnosis", record["diagnosis"])):
            if not code:
                stats[f"blank_{name}"] += 1
            elif claim[f"{name}_group"] is None:
                stats[f"unmapped_{name}"] += 1
        stats["claims"] += 1
        stats[f"service_year_{from_date.year}"] += 1
        yield "claim", claim

    for native_id in sorted(unmatched):
        stats["claims"] += 1
        stats["segment_2_only_claims"] += 1
        record = continuations[native_id]
        yield "claim", _claim(prefix + native_id, claim_type, record, header=False)


def _tree_bytes(*directories: Path) -> int:
    return sum(
        path.stat().st_size
        for directory in directories
        for path in directory.rglob("*")
        if path.is_file()
    )


def _check_staging(*directories: Path) -> int:
    used = _tree_bytes(*directories)
    if used > MAX_STAGING_BYTES:
        raise ValueError(f"Local staging uses {used} bytes, above {MAX_STAGING_BYTES}")
    return used


def _write(sources, raw_dir: Path, stage: Path) -> dict[str, Counter]:
    """Stream both archives into two Parquet files, in bounded batches."""
    schemas = {"claim": EXTERNAL_CLAIMS_SCHEMA, "segment": SEGMENTS_SCHEMA}
    paths = {"claim": stage / "claims.parquet", "segment": stage / "segments.parquet"}
    results = {}
    with (
        pq.ParquetWriter(paths["claim"], schemas["claim"], compression="zstd") as claims,
        pq.ParquetWriter(paths["segment"], schemas["segment"], compression="zstd") as segments,
    ):
        writers = {"claim": claims, "segment": segments}
        buffers: dict[str, list[dict]] = {"claim": [], "segment": []}

        def flush(kind: str) -> None:
            if buffers[kind]:
                writers[kind].write_table(
                    pa.Table.from_pylist(buffers[kind], schema=schemas[kind])
                )
                buffers[kind].clear()
                _check_staging(raw_dir, stage)

        for source in sources:
            stats: Counter = Counter()
            path = raw_dir / source.archive.filename
            for kind, row in normalize(read_records(path, source), source, stats):
                buffers[kind].append(row)
                if len(buffers[kind]) >= BATCH_ROWS:
                    flush(kind)
            if stats["records"] != source.published_records:
                raise ValueError(
                    f"{source.member} has {stats['records']} records, "
                    f"expected the published {source.published_records}"
                )
            results[source.archive.claim_type] = stats
        flush("claim")
        flush("segment")
    return results


def validate_outputs(stage: Path, results: dict[str, Counter]) -> dict[str, int]:
    """Re-read the written files, check the contract, and return claim null counts."""
    claims = pq.ParquetFile(stage / "claims.parquet")
    if not claims.schema_arrow.equals(EXTERNAL_CLAIMS_SCHEMA):
        raise ValueError("claims.parquet does not match the external claims schema")
    rows = claims.metadata.num_rows
    nulls = dict.fromkeys(EXTERNAL_CLAIMS_SCHEMA.names, 0)
    for batch in claims.iter_batches():
        for name in nulls:
            nulls[name] += batch[name].null_count
    if any(nulls[name] for name in _REQUIRED):
        raise ValueError("claims.parquet has nulls in a required field")
    if any(nulls[name] != rows for name in ABSENT_FIELDS):
        raise ValueError("claims.parquet has values in a field the source does not supply")
    if rows != sum(stats["claims"] for stats in results.values()):
        raise ValueError("claims.parquet has an unexpected row count")
    claim_ids = claims.read(columns=["claim_id"])["claim_id"]
    if pc.count_distinct(claim_ids).as_py() != rows:
        raise ValueError("claims.parquet has repeated claim_id values")

    segments = pq.ParquetFile(stage / "segments.parquet")
    if not segments.schema_arrow.equals(SEGMENTS_SCHEMA):
        raise ValueError("segments.parquet does not match the segments schema")
    if segments.metadata.num_rows != sum(stats["records"] for stats in results.values()):
        raise ValueError("segments.parquet has an unexpected row count")
    segment_ids = segments.read(columns=["claim_id"])["claim_id"]
    if pc.count_distinct(segment_ids).as_py() != rows or not pc.all(
        pc.is_in(pc.unique(segment_ids), value_set=claim_ids.combine_chunks())
    ).as_py():
        raise ValueError("segments.parquet and claims.parquet disagree on claim identity")
    return nulls


def _write_json(path: Path, content: dict) -> None:
    path.write_text(
        json.dumps(content, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8"
    )


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def fetch(raw_dir: Path, *, sources=SOURCES, download_archive=download) -> dict:
    """Download the pinned archives that are missing and record how each arrived."""
    receipt_path = raw_dir / RECEIPT_NAME
    receipt = json.loads(receipt_path.read_text()) if receipt_path.exists() else {}
    if sum(source.archive.size for source in sources) > MAX_STAGING_BYTES:
        raise ValueError("Pinned archives exceed the staging limit")
    for source in sources:
        archive = source.archive
        started = time.perf_counter()
        outcome = download_archive(archive, raw_dir, host=HOST)
        if outcome["status"] == "already_present" and archive.filename in receipt:
            continue
        receipt[archive.filename] = {
            **outcome,
            "url": archive.url,
            "sha256": archive.sha256,
            "recorded_at": _now(),
            "seconds": round(time.perf_counter() - started, 3),
        }
    partial = receipt_path.with_name(f".{RECEIPT_NAME}.part")
    _write_json(partial, receipt)
    partial.replace(receipt_path)
    _check_staging(raw_dir)
    return receipt


def process(raw_dir: Path, output_dir: Path, *, sources=SOURCES) -> dict:
    """Rebuild and atomically publish the normalized files from retained archives, offline."""
    if output_dir.exists():
        raise ValueError(f"Output directory already exists: {output_dir}")
    seconds: dict[str, float] = {}

    @contextmanager
    def timed(name: str):
        started = time.perf_counter()
        yield
        seconds[name] = round(time.perf_counter() - started, 3)

    with timed("verify_archives"):
        for source in sources:
            verify_archive(raw_dir / source.archive.filename, source.archive)
    receipt_path = raw_dir / RECEIPT_NAME
    receipt = json.loads(receipt_path.read_text()) if receipt_path.exists() else {}

    output_dir.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".cms-", dir=output_dir.parent) as staging:
        stage = Path(staging) / "output"
        stage.mkdir()
        with timed("normalize_and_write"):
            results = _write(sources, raw_dir, stage)
        with timed("validate_outputs"):
            nulls = validate_outputs(stage, results)
        with timed("hash_outputs"):
            files = {
                path.name: {
                    "sha256": file_sha256(path),
                    "bytes": path.stat().st_size,
                    "rows": pq.read_metadata(path).num_rows,
                }
                for path in sorted(stage.iterdir())
            }
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        manifest = {
            "ingestion_version": INGESTION_VERSION,
            "processed_at": _now(),
            "dataset": {
                "title": DATASET,
                "release": RELEASE,
                "sample": SAMPLE,
                "publisher": "Centers for Medicare & Medicaid Services",
                "classification": "synthetic",
                "landing_page": LANDING_PAGE,
                "terms": TERMS,
            },
            "labeled": False,
            "sources": {
                source.archive.claim_type: {
                    "url": source.archive.url,
                    "archive": source.archive.filename,
                    "archive_bytes": source.archive.size,
                    "archive_sha256": source.archive.sha256,
                    "member": source.member,
                    "published_records": source.published_records,
                    "counts": dict(results[source.archive.claim_type]),
                    "fetch": receipt.get(source.archive.filename),
                }
                for source in sources
            },
            "grain": {
                "claims.parquet": "one row per claim file and CLM_ID",
                "segments.parquet": "one row per source record (CLM_ID and SEGMENT)",
            },
            "field_mapping": {
                name: {
                    "status": status,
                    "source_column": column,
                    "note": note,
                    "type": str(EXTERNAL_CLAIMS_SCHEMA.field(name).type),
                    "nullable": EXTERNAL_CLAIMS_SCHEMA.field(name).nullable,
                    "null_count": nulls[name],
                }
                for name, (status, column, note) in FIELD_MAPPING.items()
            },
            "excluded_source_columns": EXCLUDED_COLUMNS,
            "files": files,
            "resources": {
                "seconds": seconds,
                # ru_maxrss is in bytes on macOS and KiB elsewhere.
                "peak_process_rss_bytes": rss if sys.platform == "darwin" else rss * 1024,
                "raw_bytes": _tree_bytes(raw_dir),
                "output_bytes_before_manifest": _tree_bytes(stage),
                "staging_limit_bytes": MAX_STAGING_BYTES,
                "filesystem_free_bytes": shutil.disk_usage(stage).free,
            },
            "environment": {"python": platform.python_version(), "pyarrow": pa.__version__},
        }
        _write_json(stage / "manifest.json", manifest)
        _check_staging(raw_dir, stage)
        stage.rename(output_dir)
    return manifest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m denialguard.external.cms")
    commands = parser.add_subparsers(dest="command", required=True)
    fetching = commands.add_parser("fetch", help="Download the two pinned CMS archives")
    processing = commands.add_parser("process", help="Rebuild the normalized files offline")
    for command in (fetching, processing):
        command.add_argument("--raw-dir", type=Path, required=True)
    processing.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        if args.command == "fetch":
            result = fetch(args.raw_dir)
        else:
            result = process(args.raw_dir, args.output_dir)
    except (OSError, ValueError, csv.Error, zipfile.BadZipFile) as error:
        parser.error(str(error))
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
