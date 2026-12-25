# Milestone 6A handoff

Milestone 6A packages the accepted simulation champion for raw-claim scoring,
serves it locally, and prepares an Azure ML deployment. All data is synthetic.
Nothing was provisioned, deployed, pushed or activated.

| Topic | Document |
|---|---|
| Input and output contract, risk bands, lookup rule | [milestone-6a-contract.md](milestone-6a-contract.md) |
| Package, explanations, parity method | [milestone-6a-model.md](milestone-6a-model.md) |
| Local serving, Azure configuration, identity, GitHub, costs, rollout, cleanup | [milestone-6a-azure.md](milestone-6a-azure.md) |

## Verified on the integrated code

These checks ran on commit `770207b`. Later commits on this branch may change
documents. Any later code change needs its own run.

| Check | Result |
|---|---|
| Test suite, one process per file, accepted-artifact parity enabled | 521 tests and 7 subtests passed, 0 failed, 0 skipped |
| Fresh package build | Same as Worker A's package except for `MLmodel`, which holds MLflow's generated ID and time |
| Holdout claims over HTTP against the original v3 | 1,737 claims, maximum difference 0 |
| Contract smoke over HTTP | Bounds, factors, unseen category, invalid input, version, health and repeatability passed |
| Inference environment | Equal to the hashed lock, `pip check` clean |
| Accepted data, registry, replay and earlier evidence | All 1,148 files have their original SHA-256, with no file added or removed |
| Files that existed at the accepted commit `0e09338` | None changed, including `.github/workflows`, `pyproject.toml` and `uv.lock` |

HTTP serving was a loopback process using Azure ML's inference server package.
It was not a container. The Docker image has never been built or run, and nothing
has been loaded in Azure ML.

Under the provisional bands the holdout has 1,111 low, 436 medium and 190 high
claims. The bands were fixed before scoring and were not adjusted.

Evidence is in ignored directories: `artifacts/milestone-6a-model/`,
`artifacts/milestone-6a-azure/` and `artifacts/milestone-6a-verification/`.

## Integration findings

* The first Dockerfile used a general Python image whose default command exits.
  It now extends Azure ML's Python 3.11 inference image and keeps its startup.
* The release script used one lookup date for both model versions. A later release
  or rollback would have failed its smoke check, because each version carries its
  own date. Both dates are now required, and tests cover a complete later release
  and rollback from every traffic state.

## Limits

* Parity shows that packaging preserved the model. It is not new evidence of
  quality. The Milestone 4 limits still apply: PSI alerts every day, false average
  precision alerts, no evidence of a causal or sustained recovery, and no
  adjustment for sequential testing.
* The package scores submissions from 2025-05-14 to 2025-10-01 on the simulated
  calendar. History is out of date after 2025-07-04, and responses then warn.
* For a claim scored with out-of-date history, a rate message names the last day
  with data, 2025-07-03, and not the claim's own date.
* Factors describe the model's score. They do not predict the payer's reason.
* Lookup tables include provider counts as small as one. That is acceptable for
  synthetic claims and would need review for real ones.
* The operator scripts ran only against a fake `az`. Role assignments, quota,
  gateway errors, image startup and teardown are unproven on Azure.

## Milestone 6B entry conditions

Each item needs the owner. None blocks Milestone 6A.

1. Subscription type, remaining credit and expiry, tenant and preferred region.
2. DSv2 quota in that region: 4 cores for one deployment, 8 for blue and green.
3. A dedicated disposable resource group, or approval to create one.
4. Someone able to create role assignments and a federated credential.
5. Acceptance of public HTTPS ingress with Microsoft Entra authentication.
6. Approval of a spending ceiling. The proposal is two hours and US$5, estimated
   from public East US prices retrieved on 2026-12-24.
7. Approval of the risk bands.
8. A protected `production` environment with required reviewers, if GitHub will
   perform the release.
9. Separate, explicit approval to push, provision and deploy.

## Milestone 6B acceptance plan

1. Build the image with Docker and pass the local smoke against the container.
2. Record quota, region, prices and the resource inventory before provisioning.
3. Provision, then stage blue at zero traffic. There is no live champion yet.
4. Pass the direct smoke by deployment name, then route 100 percent to blue.
5. Repeat the holdout parity check against the endpoint at the same tolerance.
6. Confirm that logs hold no claim values, and record how the gateway reports a 400.
7. Rehearse rollback to zero traffic.
8. Run cleanup inside the time box and verify by listing that no endpoint,
   workspace, storage, registry, logs or soft-deleted vault remains. Check cost
   reports again after 24 to 48 hours, because they lag.
