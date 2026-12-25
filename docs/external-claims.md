# External claims data

This work is separate from the accepted synthetic pipeline. Nothing in `denialguard.data`, `denialguard.features`, `denialguard.models` or `denialguard.experiment` reads it, and the accepted claims validator rejects its output.

- **CMS DE-SynPUF Sample 1, inpatient and outpatient:** ingested. The result is unlabeled, so it cannot train or evaluate a denial model.
- **DenialIQ:** audited from a bounded sample only. It is not suitable as external validation.

## CMS DE-SynPUF

### Permission and limits

Reviewed December 23, 2026. The download page has no click-through agreement, and we found no separate license document. Permission rests on these CMS statements:

- "a set of free downloadable files" ([FAQ](https://www.cms.gov/files/document/de-10-frequently-asked-questions.pdf), question 1)
- "The DE-SynPUF was created with the goal of providing a realistic set of claims data in the public domain" ([release page](https://www.cms.gov/data-research/statistics-trends-and-reports/medicare-claims-synthetic-public-use-files/cms-2008-2010-data-entrepreneurs-synthetic-public-use-file-de-synpuf))
- "allow data entrepreneurs to develop and create software and applications that may eventually be applied to actual CMS claims data" (release page)

The limits that apply here:

- **No population inference.** "Analytic inferences to the Medicare population should not be made when using the DE-SynPUF." ([codebook](https://www.cms.gov/files/document/de-10-codebook.pdf-0), introduction)
- **CPT codes stay restricted.** The HCPCS columns include CPT codes. "CPT–4 codes including both long and short descriptions shall be used in accordance with the CMS/AMA agreement. Any other use violates the AMA copyright." (codebook, IP-37-81 and OP-32-76). The [AMA terms CMS publishes](https://www.cms.gov/license/ama) limit use to internal use in CMS-administered programs and prohibit derivative works. We therefore keep the raw archives local, and the Parquet files hold only a count of HCPCS codes. Get a rights review before mapping or redistributing those codes.

The records are synthetic: "no beneficiary in the DE-SynPUF is an actual Medicare beneficiary."

### Commands

```bash
# Uses the network. Downloads 38,618,447 bytes, or verifies archives already present.
python -m denialguard.external.cms fetch \
  --raw-dir artifacts/external/cms-desynpuf-s1/raw

# Offline. The output directory must not exist.
python -m denialguard.external.cms process \
  --raw-dir artifacts/external/cms-desynpuf-s1/raw \
  --output-dir artifacts/external/cms-desynpuf-s1/normalized
```

`artifacts/` is ignored by Git. `fetch` accepts only HTTPS on `www.cms.gov`, stops at the pinned size, and names a file only after its SHA-256 matches. CMS publishes no checksums, so the pinned hashes identify the bytes first retrieved on December 23, 2026. They detect later changes but do not prove authenticity beyond HTTPS.

`process` streams each CSV from its ZIP without extracting it. It checks the single expected member, its uncompressed size, the CRC, the exact header, every record and the published record count. It re-reads the finished files, then renames the staging directory into place. A failure publishes nothing. Raw archives plus outputs may not exceed 1,000,000,000 bytes.

### Outputs

| File | Grain | Rows |
| --- | --- | --- |
| `claims.parquet` | One claim: a claim file and `CLM_ID` | 846,520 |
| `segments.parquet` | One source record: `CLM_ID` and `SEGMENT` | 857,563 |
| `manifest.json` | Sources, terms, hashes, counts, field mapping, timings, memory and disk use | |

| Claim file | Records | CMS published records | Claims | Two-segment claims | Segment 2 only |
| --- | --- | --- | --- | --- | --- |
| Inpatient | 66,773 | 66,773 | 66,705 | 68 | 0 |
| Outpatient | 790,790 | 790,790 | 779,815 | 10,975 | 278 |

Published counts come from Table 2 of the [user manual](https://www.cms.gov/research-statistics-data-and-systems/downloadable-public-use-files/synpufs/downloads/synpuf_dug.pdf). CMS counts records, so a claim with two segments counts twice there.

Segment 2 records have no dates, and their provider often differs from segment 1 (48 inpatient and 7,655 outpatient claims). The claim row therefore uses segment 1. The 278 outpatient claims with only a segment 2 record are kept, with a null service date and diagnosis group.

Service dates run from November 27, 2007 to December 31, 2010. CMS assigns years by claim end date, which explains the 536 claims that start in 2007. Volume falls in 2010 because of beneficiary deaths and disclosure treatment.

### Mapping to the 16 claim fields

`claims.parquet` uses the accepted names, order and types. Only the identifiers, payer and place of service are required. An unsupported field is always null, never a default.

| Field | Status | Source and meaning |
| --- | --- | --- |
| `claim_id` | Derived | `CLM_ID`, prefixed with release, sample and claim file |
| `patient_id` | Native | `DESYNPUF_ID`, a synthetic join key |
| `provider_id` | Native | `PRVDR_NUM`, a randomized institution code |
| `payer_id` | Constant | `MEDICARE`, from the release description |
| `procedure_group` | Derived | ICD-9-CM Volume 3 chapter of `ICD9_PRCDR_CD_1`. Null for 28,474 inpatient and 779,615 outpatient claims |
| `diagnosis_group` | Derived | ICD-9-CM chapter of `ICD9_DGNS_CD_1`. Null for 347 claims |
| `place_of_service` | Derived | The claim file type, not a CMS place-of-service code |
| `service_date` | Native | `CLM_FROM_DT`, perturbed by CMS. Null for 278 claims |
| `billed_amount` | Absent | The release has payments and liabilities but no provider charge |
| `submitted_date` | Absent | No submission or receipt date |
| `adjudicated_date` | Absent | No processing date |
| `auth_on_file` | Absent | No authorization field |
| `missing_field_count` | Absent | Blanks reflect CMS suppression, not submission-time completeness |
| `possible_duplicate` | Absent | Undefined without submission order and a complete procedure key |
| `denied`, `denial_reason` | Absent | No claim-level denial outcome. Zero payment is not a denial label |

The ICD-9 chapter groups are not the simulator's `procedure_group` and `diagnosis_group` categories, so the accepted encoder must not be applied to them.

Procedure slots 2–6 are ignored because they contain many diagnosis codes. The most common "secondary procedure" value is 4019, the diagnosis code for hypertension.

Payments, liabilities, DRG, utilization days, discharge date and physician identifiers appear in neither Parquet file. The manifest lists every excluded column. `segments.parquet` is a lineage file and includes claim end dates, so do not use it as a scoring input.

### Measured run

One run on the 8-core worker, Python 3.11.2 and PyArrow 24.0.0: 21 seconds of processing (19.7 of them normalizing and writing), 759 MB peak process RSS, 38.6 MB of raw archives and 34.2 MB of Parquet. The two downloads took 2.8 seconds. Repeated runs produced identical Parquet files.

## DenialIQ audit

### Permission, provenance and privacy

[DenialIQ](https://www.kaggle.com/datasets/nudratabbas/denialiq-120k-medical-claims-x12-denial-codes) is by Nudrat Abbas, version 2, listed as [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). That license permits this use with attribution, and requires share-alike for distributed adaptations. It cannot grant rights to the CPT codes in the file. We store and distribute no records or derived data.

The publisher states "This dataset is fully synthetic and privacy-safe." No generator code is published, so this is the publisher's claim, not a verified fact. In the sample, every row has `synthetic_flag` true and no email, US phone or SSN pattern appears. The documented schema has no patient or provider identifier.

### Sampling

```bash
# Uses the network. Reads 2,621,440 bytes into memory and writes aggregates only.
python -m denialguard.external.denialiq_audit \
  --output artifacts/external/denialiq-audit/report.json
```

The audit reads one seeded random 128 KiB range from each of 16 equal strata of the 25,514,766-byte claims file, plus sixteen 32 KiB ranges of the split file. It refuses any response that is not the exact range requested before reading the body. Limits are 3 MiB and 15,000 rows. This is a cluster sample, so treat shares as approximate.

### Findings

All figures describe the 9,842 sampled rows, about 8% of the file. The publisher reports 120,000 rows. Row size implies about 119,936, which is consistent but is not an exact count.

| Outcome | Rows | Share |
| --- | --- | --- |
| Paid | 5,093 | 51.7% |
| Denied | 2,838 | 28.8% |
| Partial pay | 1,231 | 12.5% |
| Pending | 680 | 6.9% |

- **One field gives away the label.** Documentation completeness is 0.20–0.72 for every denied claim and 0.75–1.00 for every paid claim, so it separates them perfectly (ROC-AUC 1.000). Against paid and partial pay together, ROC-AUC is 0.987.
- **Authorization is a second proxy.** All 718 paid or denied claims with authorization recorded as not obtained were denied, including 301 where it was not required.
- **Ordinary signals are weak.** Claim amount (0.501) and submission date (0.506) carry almost no signal alone. Denial shares differ little by payer type (33–37%).
- **Outcome maturity cannot be checked.** Submissions run from January 1, 2021 to June 30, 2024, and there is no adjudication date. Pending claims are spread evenly across years, so they do not behave like recent, unresolved claims.
- **The publisher's split is not chronological.** Train, validation and test each span almost the full date range.
- **Labels are partly inconsistent.** Of 15 denial reason codes seen, 5 map to more than one denial category.
- **No duplicates appeared** by claim ID or by content within the sample. This says little about the whole file, because a sample misses most duplicate pairs.

The file has no patient ID, provider ID, service date or adjudication date. It therefore cannot support the accepted provider denial rate, days to submit, duplicate flag or 30-day maturity rule. After removing the proxies, a model would mostly be learning an undocumented generator. We recommend against using DenialIQ to validate denial performance.
