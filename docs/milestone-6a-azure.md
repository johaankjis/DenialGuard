# DenialGuard Milestone 6A Azure serving

The configuration targets synthetic claims, an Azure public-cloud managed online
endpoint, and a versioned MLflow model with an explicit scoring script and
environment. The first candidate is `denialguard-xgboost-calibrated:3`.
Azure ML stages are unavailable for deployment. Azure ML alias support is
unconfirmed. Release role tags are descriptive. The deployment's explicit model
reference and the endpoint's traffic map control serving.

## Tools and package integrity

| Tool or package | Version checked on 2026-12-24 | Use |
| --- | --- | --- |
| Azure CLI | 2.94.1 | Operator CLI |
| `ml` extension | 2.44.1, minimum CLI core 2.15.0 | Register and operate endpoints |
| `azure-ai-ml` | 1.36.0 | Offline YAML loading in a separate environment |
| `azureml-inference-server-http` | 1.6.1 | HTTP runtime |
| `azureml-ai-monitoring` | 1.0.0 | Version checked. The runtime omits this package and disables data collection. |
| `azureml-mlflow` | 1.62.0.post7 | Its `mlflow-skinny<=3.18.0` requirement conflicts with MLflow 3.19.0. Asset registration uses the CLI. |

The [CLI extension index](https://aka.ms/azure-cli-extension-index-v1) and
downloaded wheel agree on SHA-256
`cd3560174fa6e34990dd353959e69413a21f84bcb322a90c3d6ba4ebfc57cbd9`.
The extension pins its own SDK to 1.34.1. Keep CLI, offline SDK validation,
inference, and the accepted repository lock in separate environments.
Package metadata was retrieved from [Azure CLI](https://pypi.org/project/azure-cli/2.94.1/),
[Azure ML SDK](https://pypi.org/project/azure-ai-ml/1.36.0/),
[inference server](https://pypi.org/project/azureml-inference-server-http/1.6.1/),
[monitoring](https://pypi.org/project/azureml-ai-monitoring/1.0.0/) and
[Azure ML MLflow plugin](https://pypi.org/project/azureml-mlflow/1.62.0.post7/).

1. Obtain the immutable package from the reviewed build and its
   `package-manifest.json` SHA-256 from an independent approval record. Record
   the source commit, MLflow model URI, promotion decision digest and artifact
   run or registry version in that record. A digest read from the artifact's
   own mutable download location gives no independent assurance.
2. In a trusted release checkout with Worker A's packaging module, run
   `prepare.py` with the expected manifest digest. It calls Worker A's verifier
   before preparing the scoring directory. It generates a second inventory
   containing an exact relative filename-to-SHA-256 mapping for the model
   directory, including `MLmodel`, bundled Python code and serialized data.
3. The operator verifies that inventory before upload. `stage` registers the
   original directory with `type: mlflow_model`, downloads the exact Azure
   version to a private temporary directory, and verifies the downloaded file
   set and hashes. To retrieve a model for audit, use
   `az ml model download --name denialguard-xgboost-calibrated --version "$VERSION" --download-path "$AUDIT_DIR" --subscription "$SUBSCRIPTION_ID" --resource-group "$GROUP" --workspace-name "$WORKSPACE"`
   and verify with the independently approved package manifest before loading.
4. The code asset carries `model-inventory.json`. The trusted release operation
   separately pins its SHA-256 in the deployment's
   `DENIALGUARD_INVENTORY_SHA256` environment variable. Startup checks the
   inventory digest, then rejects extra, missing, altered and symbolic-link
   model files before calling `mlflow.pyfunc.load_model`. It imports the
   serving contract from the verified model bundle. A storage writer alone
   cannot make a modified model pass startup. Principals able to change the
   deployed code and configuration remain inside the release trust boundary.
   Keep the staged local directory private and the initialized model mount
   read-only to the serving process. The check covers the files at startup.

The scorer returns the frozen prediction envelope and contract HTTP 400 JSON
errors. An unexpected failure returns HTTP 500 with `internal_error` and the
generic message “Scoring failed.” The on-process smoke includes raw malformed
JSON, duplicate members and non-finite literals. Scoring errors and logs carry
field names and fixed text only. The deployment disables Application Insights
integration and all four data collector streams. Keep platform diagnostics
limited to status, latency, resource health and aggregate metrics. Azure's
gateway documents HTTP 424 for model errors and exposes the model status
separately. The remote smoke recognizes 424 with a model-status header of 400
and still checks the JSON contract. Verify the gateway's body behavior in the
first live rehearsal.

## Local serving

Microsoft excludes no-code MLflow deployments from local endpoint testing. The
explicit script runs under Azure ML's inference HTTP server in both paths.
Python 3.11 and glibc 2.28 or newer on Linux x86_64 are required for this lock.
The lock contains 105 pinned wheels with individual SHA-256 hashes. Resolve
`requirements.in` for CPython 3.11 and Linux x86_64, record the binary-only
`pip install --dry-run --ignore-installed --report` selection, and keep the
hash of each selected wheel when refreshing the lock. Install with both
`--require-hashes` and `--only-binary=:all:` and run `pip check`.

From the repository root, set `MODEL_DIR` to the Worker A model directory,
`MANIFEST` to its sibling manifest, and `MANIFEST_SHA256` to its approved
digest. Use an empty private working area outside the repository. `prepare.py`
expects a new output directory. `serve.py` calls the pinned `azmlinfsrv`
entry point with its host bound to loopback because 1.6.1 exposes no CLI bind
flag. The working directory is the scoring code directory.

```bash
REPO="$PWD"
WORK="$(mktemp -d)"
python3.11 -m venv "$WORK/inference"
"$WORK/inference/bin/python" -m pip install --require-hashes --only-binary=:all: \
  -r deploy/azure/scoring/requirements.lock
"$WORK/inference/bin/python" -m pip check
DIGEST="$(uv run --locked --extra tracking python deploy/azure/prepare.py \
  --model "$MODEL_DIR" --manifest "$MANIFEST" --manifest-sha256 "$MANIFEST_SHA256" \
  --output "$WORK/code")"
(
  cd "$WORK/code"
  DENIALGUARD_INVENTORY_SHA256="$DIGEST" PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 \
    "$WORK/inference/bin/python" "$REPO/deploy/local/serve.py" \
    --entry_script score.py --model_dir "$MODEL_DIR" --port 58741 --health_port 58741
)
```

With that process running, the same client can test the packaged model or the
stub. Pass the model's version and lookup date. The built-in fixture uses a
synthetic claim from the frozen date range.

```bash
python3 deploy/local/smoke.py --url http://127.0.0.1:58741/score \
  --model-version 3 --lookup-as-of 2025-07-03 --check-health
```

The Dockerfile extends Azure ML's own Python 3.11 inference image, pinned to
digest `sha256:487553bb00944fea6f10740b62a05c4e6a18fa4f5655417b1300607939947534`.
Its published config runs `runsvdir /var/runit` as `dockeruser`. The bundled
`gunicorn/run` script starts the `azmlinfsrv` found first on `PATH`, here the one
from our lock, behind nginx on port 5001. The Dockerfile keeps that command. An
earlier draft used a general Python image whose default command is `python3`, and
that container would have exited at startup. The config and startup scripts were
read from the registry without credentials. Docker and Podman were absent, so the
image was neither built nor executed. Process validation used Python 3.11.18.

```bash
docker build --platform=linux/amd64 -t denialguard-inference:local deploy/azure/scoring
docker run --rm --platform=linux/amd64 -p 127.0.0.1:58741:5001 \
  --mount "type=bind,src=$WORK/code,dst=/var/azureml-app,readonly" \
  --mount "type=bind,src=$MODEL_DIR,dst=/model,readonly" \
  -e AZUREML_ENTRY_SCRIPT=score.py -e AZUREML_MODEL_DIR=/model \
  -e DENIALGUARD_INVENTORY_SHA256="$DIGEST" \
  denialguard-inference:local
```

## Azure prerequisites and operator runbook

Use a disposable workspace in a dedicated resource group. Confirm the
subscription, region, quota, names and policy before creating resources. The
templates use East US, public HTTPS with Microsoft Entra authentication, and a
single CPU instance. Enable the required providers under the owner's normal
procedure, including `Microsoft.MachineLearningServices`, `Microsoft.Storage`,
`Microsoft.ContainerRegistry`, `Microsoft.KeyVault`, `Microsoft.Insights`,
`Microsoft.OperationalInsights` and `Microsoft.ManagedIdentity`.

The owner first confirms `az group exists --name "$GROUP" --subscription "$SUBSCRIPTION_ID"`
returns false for a project-created group. Create that group with tags
`denialguard-created=true`, `denialguard-project=milestone-6a` and
`denialguard-workspace=$WORKSPACE`. For an owner-provided group, omit the
`denialguard-created` tag. Resource names and IDs in the templates are
placeholders. The operator CLI rejects those placeholders.

- Deploy `infra/demo-dependencies.bicep` at resource-group scope with
  `workspaceName=$WORKSPACE`, a unique lowercase alphanumeric `suffix` and
  the approved `location`. It declares a Standard LRS storage account, Basic
  ACR, Standard Key Vault, Log Analytics, workspace-based Application Insights
  and the endpoint user-assigned managed identity. The template tags each with
  the project and workspace. Purge protection is disabled in the template to
  allow immediate demo teardown where subscription policy permits.
- Create the Azure ML workspace using `infra/workspace.yml` and
  `az ml workspace create --file deploy/azure/infra/workspace.yml --resource-group "$GROUP" --subscription "$SUBSCRIPTION_ID" --set ...`.
  Fill `name`, `resource_group`, `location`, `tags.denialguard-workspace`,
  `storage_account`, `container_registry`, `key_vault` and
  `application_insights` using the confirmed names and Bicep outputs.
  Use system-managed workspace identity and identity-based default datastores.
  Confirm the workspace identity can write its default storage and use the
  attached services. Record the actual associated resource IDs before releasing.
- Pre-create the versioned inference environment with
  `az ml environment create --file deploy/azure/environment.yml --subscription "$SUBSCRIPTION_ID" --resource-group "$GROUP" --workspace-name "$WORKSPACE"`.
  The first Azure image build can run when needed. Increment the environment
  version for changes. The Azure environment uses the same Dockerfile and lock,
  and the explicit code asset supplies the score script.
- `infra/registry.yml` is optional. A workspace-local model suffices for
  this demo. An owner who needs cross-workspace distribution can create an
  Azure ML registry in one approved region, with its own managed backing
  resources, and separately validate registry asset permissions. Deployments
  from a registry must name `azureml://registries/<registry>/models/<model>/versions/<version>`.
  The included stage command uses the workspace registry and its
  `azureml:<name>:<version>` reference.
- The owner can pre-create the `endpoint.yml` endpoint when assigning
  endpoint-scoped roles. Use the confirmed name and Bicep's endpoint identity
  ARM ID, keeping `aad_token` and the project tag. A first release can also
  create it under a principal specifically granted workspace-scoped endpoint
  creation and identity assignment.

The following Bash examples assume the owner has already filled the named
variables, prepared `$WORK/code` and reviewed the target. Each command prints
the plan unless it receives `--execute` and the exact
`--confirm "<subscription id> <resource group> <workspace> <endpoint>"` text.
Use the same target and avoid parallel changes to the same endpoint. Existing
rollout files are local operator records. Keep them private and use the same
file for all steps in one later release.

```bash
OPS=(python3 deploy/azure/operations.py)
SCOPE=(--subscription "$SUBSCRIPTION_ID" --group "$GROUP" --workspace "$WORKSPACE" --endpoint "$ENDPOINT")
read -r -p 'Type subscription ID, resource group, workspace and endpoint: ' CONFIRM
EXEC=(--execute --confirm "$CONFIRM")
MODEL=(--version 3 --deployment blue)
PACKAGE=(--model "$MODEL_DIR" --scoring-dir "$WORK/code" --inventory-sha256 "$DIGEST"
         --environment-version 1 --identity "$ENDPOINT_IDENTITY_ARM_ID")

# Print a plan, then stage blue at zero and invoke it by deployment name.
"${OPS[@]}" stage "${SCOPE[@]}" "${MODEL[@]}" "${PACKAGE[@]}"
"${OPS[@]}" stage "${SCOPE[@]}" "${MODEL[@]}" "${PACKAGE[@]}" "${EXEC[@]}"
# Repeat direct smoke, then route all traffic and smoke the routed endpoint.
"${OPS[@]}" shift "${SCOPE[@]}" "${MODEL[@]}" --step first "${EXEC[@]}"
# First-release rollback sets traffic to zero and removes blue.
"${OPS[@]}" rollback "${SCOPE[@]}" "${MODEL[@]}" "${EXEC[@]}"
```

There is no live champion before the first direct blue smoke. Creation uses
the default zero traffic. Azure's direct invocation header
`azureml-model-deployment: blue` bypasses traffic assignment. After promotion,
a failed routed smoke stops the script with live traffic still recorded in
Azure. Invoke the appropriate rollback or investigate immediately.

For a later release with blue at 100%, prepare and verify the candidate and
set `MODEL=(--deployment green --version "$VERSION" --previous-version "$PREVIOUS_VERSION" --lookup-as-of "$LOOKUP_DATE")`.
Each model version has its own lookup date, so `shift` and `rollback` also need
`--previous-lookup-as-of "$PREVIOUS_LOOKUP_DATE"`. The smoke claim is dated on the
lookup date of the version under test. The mixed canary check uses the newer date,
which requires the two dates to be at most 90 days apart.
Update `PACKAGE` with the new paths and digest. Use `stage` at zero,
`shift --step canary --state "$WORK/rollout.json"` for 90/10, and
`shift --step promote --state "$WORK/rollout.json"` after at least five minutes.
The promote step checks both deployments directly and confirms both versions
serve unpinned synthetic requests in a bounded sample at 90/10. During the
canary also review Azure Monitor status-code rates, latency, saturation and
provisioning state before running promote. After 100% on green, wait at least
ten minutes and review the same metrics. Run
`shift --step retire --state "$WORK/rollout.json"` to smoke the routed endpoint
and delete blue. A later release can reuse whichever slot is inactive.
`rollback` restores the previous deployment to 100% and the new one to zero
while both exist. After retirement, restore using the pinned previous asset
and a new staged deployment. Blue and green have identical probe settings,
one concurrent request per replica, a ten-second scoring deadline, and count 1.
Microsoft recommends at least three replicas for production availability.

Teardown uses a separate owner-authorized principal and the typed confirmation.

```bash
"${OPS[@]}" cleanup "${SCOPE[@]}" --state "$WORK/cleanup-inventory.json"
"${OPS[@]}" cleanup "${SCOPE[@]}" --state "$WORK/cleanup-inventory.json" "${EXEC[@]}"
```

The script captures the tagged ARM IDs before mutating, drops traffic, deletes
deployments and endpoint, permanently deletes the workspace, deletes a tagged
optional Azure ML registry, and removes the dedicated dependencies. It requests
forced Log Analytics deletion, checks for Key Vault soft-delete and purges the
matching recorded vault ID. If policy blocks purge, the retained soft-deleted
vault remains visible and cleanup reports failure. Keep the inventory for retries.
It lists resources after deletion and only removes an empty group with the
project-created tag and matching project and workspace tags. Shared dependencies
and other workspaces or endpoints must have a separate owner-managed lifecycle.
Optional Azure ML registry backing resources are service-managed and can outlive
the initial delete request. The script verifies the registry and its recorded
managed resource group by listing across the subscription. Address unexpected remaining resources with
the owner after identifying their ownership. Azure can add an untagged
`Application Insights Smart Detection` action group to the resource group. Cleanup
then names it and keeps the group, and the owner decides whether to delete it. Cloud teardown and eventual
consistency behavior remain to be tested on the authorized demo subscription.

## Identities and GitHub

Use a Microsoft Entra application service principal for GitHub releases and the
Bicep user-assigned managed identity for the endpoint. Configure the release
application's federated credential with issuer
`https://token.actions.githubusercontent.com`, audience
`api://AzureADTokenExchange` and subject
`repo:<OWNER>/<REPOSITORY>:environment:production`. Replace the subject
placeholders with the exact case-sensitive GitHub repository path. Save
`AZURE_CLIENT_ID`, `AZURE_TENANT_ID`, `AZURE_SUBSCRIPTION_ID`, the target
resource names, the endpoint identity ARM ID, and reviewed references and
digests as GitHub variables. Use the protected environment for target and
approval variables, and leave the repository's `DENIALGUARD_AZURE_ENABLED`
unset. No client secret, account key or stored Entra access token is required.

The following custom role names describe assignments for this project. Prefix
the listed Azure ML actions with `Microsoft.MachineLearningServices/`.
Keep custom role definition assignable scopes narrow, and make the actual
role assignments at the resource scopes listed here. Confirm the CLI's
effective permissions in the authorized environment before a live release.

| Principal and activity | Role and scope | Permissions |
| --- | --- | --- |
| GitHub release, model registration and code upload | Custom **DenialGuard AML Release Assets**, at the named workspace | `workspaces/read`, `workspaces/datastores/read`, `workspaces/models/read`, `workspaces/models/write`, `workspaces/models/versions/read`, `workspaces/models/versions/write`, `workspaces/codes/read`, `workspaces/codes/write`, `workspaces/codes/versions/read`, `workspaces/codes/versions/write`, `workspaces/environments/read`, `workspaces/environments/versions/read`. The owner prepares the versioned environment. |
| GitHub release, identity-based artifact upload and verification readback | Built-in **Storage Blob Data Contributor**, on the workspace default blob datastore container used for the model and code uploads | Blob data-plane access. Scope any additional required container separately after verifying the workspace's actual datastore paths. |
| GitHub release, enumerate endpoints to confirm target | Custom **DenialGuard AML Endpoint Inventory**, at the named workspace | `workspaces/onlineEndpoints/read`. |
| GitHub release, manage a pre-created endpoint and deployments | Custom **DenialGuard AML Endpoint Release**, at the named online endpoint | `workspaces/onlineEndpoints/read`, `workspaces/onlineEndpoints/write`, `workspaces/onlineEndpoints/deployments/read`, `workspaces/onlineEndpoints/deployments/write`, `workspaces/onlineEndpoints/deployments/delete`, `workspaces/onlineEndpoints/deployments/skus/read`. Keep endpoint destruction with the teardown principal. |
| GitHub release and authorized scorers | Custom **DenialGuard AML Score**, at the named endpoint | `workspaces/onlineEndpoints/score/action`. |
| Owner bootstrap, associate the endpoint identity | Built-in **Managed Identity Operator**, on that user-assigned identity alone | Allows assignment of the identity when creating the endpoint. The bootstrap principal also needs endpoint creation permissions at the workspace and appropriate access to create the dedicated Azure resources. |
| Endpoint identity, private image pull | Built-in **AcrPull**, at the workspace ACR | Registry pull for this RBAC-mode Basic ACR. A separately configured ABAC-mode ACR uses **Container Registry Repository Reader** with a repository condition. |
| Endpoint identity, registered model and code | Built-in **Storage Blob Data Reader**, on the workspace default storage account as documented for the Azure ML initializer | Read artifact blobs. Verify access at the necessary container scopes first when the workspace's platform settings support that narrower assignment. |

A workspace identity has its own backing-service access. For the identity-based
default datastore, Azure documents **Storage Blob Data Contributor** on the
workspace storage account for that identity. Azure ML environment image builds
need a workspace or designated build identity with the privileges required by
the workspace/ACR setup. When explicit image push is required, assign
**AcrPush** to that build identity at the dedicated ACR. Grant teardown
permissions to an owner-controlled principal and grant **Key Vault Purge
Operator** only at the scope required to purge that demo vault, since the
active vault's resource scope no longer exists after soft-delete. Workspace
or subscription policy can affect these assignments and the image build path.

Prefer managed endpoint Microsoft Entra `aad_token` authentication with
short-lived tokens scoped to `https://ml.azure.com` and the caller's
endpoint-scoped score role. Endpoint keys are reusable shared credentials and
require secure distribution, rotation and separate revocation controls. An
Azure ML `aml_token` is a distinct short-lived workspace-issued credential.
The public HTTPS template makes this synthetic demo accessible to authorized
scorers. An owner requiring private ingress must separately configure a
workspace private endpoint and runner network access.

Use the repository's pre-existing `production` environment with required
reviewers, prevention of self-review, administrator bypass disabled where
available, and deployment branches restricted to the protected default
branch. Require approval of the exact candidate and artifact digest. Give
`id-token: write` only to the approved deployment job.

The disabled example under `deploy/azure/github/` shows the existing
`deploy.yml` verification before the `production` environment and login. When
integrating, retain that existing verification of the decision artifact,
digest, source SHA, prior champion, promoted candidate, passing statistical
gates and pre-existing reviewer protection. Put OIDC and stage only after
`needs: verify` in the approved job. Recheck the current champion against the
durable promotion authority after approval, and serialize release with any
operator traffic changes. The example requires both a typed confirmation and
an explicit enable switch. It expects a trusted producer to publish a serving
package for that same verified candidate. It stages at zero traffic and leaves
traffic promotion to the operator protocol. The accepted workflow continues to
report `deployed=false`.

## Costs, quota and the live-demo decision

Indicative public USD retail prices retrieved 2026-12-24 for East US
(`eastus`). The VM rows use Linux pay-as-you-go consumption on-demand meters,
excluding Spot, low-priority and Windows meters. Idle and active mean an
allocated replica with zero or nonzero requests. Both consume VM time, and
a zero-traffic candidate also consumes VM time. The rates assume ordinary
operation without a platform upgrade.

| Item | Idle per hour | Active per hour | Two deployments per hour | Source and assumptions |
| --- | ---: | ---: | ---: | --- |
| `Standard_DS2_v2` | $0.146 | $0.146 | $0.292 | [Azure Retail Prices API](https://prices.azure.com/api/retail/prices). Recommended first demo SKU, 2 vCPUs, balance of price and memory. |
| `Standard_DS3_v2` | $0.293 | $0.293 | $0.586 | [Azure Retail Prices API](https://prices.azure.com/api/retail/prices). 4 vCPUs and additional memory if measured startup or scoring needs it. |
| `Standard_F2s_v2` | $0.0846 | $0.0846 | $0.1692 | [Azure Retail Prices API](https://prices.azure.com/api/retail/prices). 2 vCPUs. Microsoft flags this smaller SKU for possible memory, disk or probe issues. |

| Other resource or meter, East US | Indicative basis | Applies when |
| --- | --- | --- |
| AML workspace and endpoint | Dependent services and deployment compute drive this estimate | Dedicated workspace, no training compute or optional Azure ML registry assumed. [AML costs](https://learn.microsoft.com/en-us/azure/machine-learning/concept-plan-manage-cost?view=azureml-api-2) |
| Storage account | Standard LRS General Block Blob first tier $0.024/GB-month | Model/code bytes, plus storage transactions, image-build artifacts and eligible egress. [Azure Retail Prices API](https://prices.azure.com/api/retail/prices) |
| Basic ACR | $0.1666/day, excess store meter $0.10/GB-month, eligible task compute $0.0001/vCPU-second | While the registry remains. The Basic tier includes 10 GiB of storage. Build costs depend on the actual build path and duration. [ACR SKU limits](https://learn.microsoft.com/en-us/azure/container-registry/container-registry-skus) · [Azure Retail Prices API](https://prices.azure.com/api/retail/prices) |
| Standard Key Vault | $0.03/10,000 standard operations | Usage-based. Avoid certificate renewals, premium keys and HSMs in this demo. [Azure Retail Prices API](https://prices.azure.com/api/retail/prices) |
| Application Insights and Log Analytics | Analytics Logs $2.30/GB ingestion above the quoted tier threshold, retention meter $0.10/GB-month where billed | Workspace-based Application Insights bills through the linked Log Analytics workspace. Retention, ingestion and alerts depend on settings and allowances. [Azure Retail Prices API](https://prices.azure.com/api/retail/prices) |
| Network, diagnostics and optional Azure ML registry | Region, bytes, meters and registry replication determine the cost | No paid private networking or extra registry planned. Account for outbound data, diagnostics and the backing resources if the owner enables them. [Managed endpoint costs](https://learn.microsoft.com/en-us/azure/machine-learning/how-to-view-online-endpoints-costs?view=azureml-api-2) |

Microsoft lists all three SKUs for managed endpoints. None of these rows is
marked exempt from the 20% upgrade reservation. Azure ML applies
`ceil(1.2 × instance_count) × cores_per_VM` per deployment. For
`Standard_DS2_v2`, request capacity for 4 quota cores for one deployment
and 8 for the two concurrently in the DSv2 family, plus sufficient regional
Azure ML quota and service capacity. For `Standard_DS3_v2` the equivalent
values are 8 and 16 cores. The reserve normally consumes quota and is billed
only when used for system-initiated operations. A deployment that fails after
compute allocation can still incur charges. Public SKU support and prices do
not establish private subscription availability.

Proposed demo boundary for owner approval is **two hours wall-clock and a
US$5 estimated spend ceiling**, with one `Standard_DS2_v2` deployment,
synthetic traffic and same-day verified teardown. Two compute hours cost
$0.292 at the quoted rate. As a bounded planning scenario, allow one Basic ACR
day ($0.1666), up to 20 billed build vCPU-minutes ($0.12), up to 0.1 GB
of charged Analytics Logs ($0.23), plus storage, operations and a contingency.
If a later 30-minute overlap is specifically rehearsed within those two hours,
add $0.073 of compute. Schedule the teardown operator before provisioning.
Reserve the last 30 minutes for cleanup, stop on suspected cost overruns,
and verify listings before the window closes. A budget alert and the
Log Analytics daily cap are aids to observation. Azure usage reporting can
lag, and $5 is an approval boundary rather than an Azure-enforced stop.

**Owner questions and read-only checks**

- Which subscription, tenant and region should the demo use, and is public
  internet ingress with Entra acceptable under policy?
  `az account show --subscription "$SUBSCRIPTION_ID" --query '{id:id,tenantId:tenantId,state:state}'`,
  `az account list-locations --subscription "$SUBSCRIPTION_ID" --query '[].name'`,
  and `az policy assignment list --scope "$RESOURCE_GROUP_ARM_ID" --disable-scope-strict-match`.
- What are the available Azure ML regional and DSv2-family cores, and can that
  subscription allocate the SKU today?
  `az ml compute list-usage --subscription "$SUBSCRIPTION_ID" --resource-group "$GROUP" --workspace-name "$WORKSPACE" --location "$REGION"`
  and
  `az vm list-skus --subscription "$SUBSCRIPTION_ID" --location "$REGION" --resource-type virtualMachines --size Standard_DS2_v2 --all`.
  VM SKU restrictions are a supplemental signal. The live managed service makes
  the allocation decision.
- Is the group disposable, and are the AML dependencies dedicated and purgeable?
  `az group show --name "$GROUP" --subscription "$SUBSCRIPTION_ID"`,
  `az resource list --resource-group "$GROUP" --subscription "$SUBSCRIPTION_ID"`,
  `az ml workspace show --name "$WORKSPACE" --resource-group "$GROUP" --subscription "$SUBSCRIPTION_ID"`,
  and `az keyvault show --name "$VAULT_NAME" --subscription "$SUBSCRIPTION_ID" --query properties.enablePurgeProtection`.
- Which negotiated rates, credits, currency, spend limits and billing alerts
  apply, and who monitors costs during and after the two-hour window?
  `az billing account list --subscription "$SUBSCRIPTION_ID"`,
  `az consumption usage list --subscription "$SUBSCRIPTION_ID" --start-date "$START_DATE" --end-date "$END_DATE"`
  where supported, and
  `az consumption budget list --subscription "$SUBSCRIPTION_ID" --resource-group "$GROUP"`.
  The owner should confirm the private price sheet, balance and alerts in Cost
  Management if their billing agreement exposes these through a different API.
  Those values and actual owner quota remain unknown.
- What repository and reviewer group own `production`, which endpoint
  principals should score, and who can run teardown and resolve a purge block?
  After the owner configures access, inspect its scope with
  `az role assignment list --scope "$ENDPOINT_ARM_ID" --include-inherited --subscription "$SUBSCRIPTION_ID"`
  and the environment settings with `gh api "repos/$GITHUB_REPOSITORY/environments/production"`.

## Official references

Microsoft Learn metadata was captured directly from each page. The
[GitHub OIDC documentation](https://docs.github.com/en/actions/how-tos/secure-your-work/security-harden-deployments/oidc-in-azure)
was accessed on 2026-12-24 and has no Microsoft `ms.date` field.

| Official page | `ms.date` | Accessed |
| --- | --- | --- |
| [how-to-deploy-mlflow-models-online-endpoints](https://learn.microsoft.com/en-us/azure/machine-learning/how-to-deploy-mlflow-models-online-endpoints?view=azureml-api-2) | 2026-03-11 | 2026-12-24 |
| [how-to-safely-rollout-online-endpoints](https://learn.microsoft.com/en-us/azure/machine-learning/how-to-safely-rollout-online-endpoints?view=azureml-api-2) | 2026-02-08 | 2026-12-24 |
| [how-to-manage-models-mlflow](https://learn.microsoft.com/en-us/azure/machine-learning/how-to-manage-models-mlflow?view=azureml-api-2) | 2025-11-13 | 2026-12-24 |
| [reference-yaml-deployment-managed-online](https://learn.microsoft.com/en-us/azure/machine-learning/reference-yaml-deployment-managed-online?view=azureml-api-2) | 2026-05-12 | 2026-12-24 |
| [reference-managed-online-endpoints-vm-sku-list](https://learn.microsoft.com/en-us/azure/machine-learning/reference-managed-online-endpoints-vm-sku-list?view=azureml-api-2) | 2025-10-18 | 2026-12-24 |
| [how-to-inference-server-http](https://learn.microsoft.com/en-us/azure/machine-learning/how-to-inference-server-http?view=azureml-api-2) | 2026-03-12 | 2026-12-24 |
| [how-to-manage-quotas](https://learn.microsoft.com/en-us/azure/machine-learning/how-to-manage-quotas?view=azureml-api-2) | 2026-01-27 | 2026-12-24 |
| [how-to-authenticate-online-endpoint](https://learn.microsoft.com/en-us/azure/machine-learning/how-to-authenticate-online-endpoint?view=azureml-api-2) | 2026-03-24 | 2026-12-24 |
| [concept-endpoints-online-auth](https://learn.microsoft.com/en-us/azure/machine-learning/concept-endpoints-online-auth?view=azureml-api-2) | 2025-11-14 | 2026-12-24 |
| [how-to-github-actions-machine-learning](https://learn.microsoft.com/en-us/azure/machine-learning/how-to-github-actions-machine-learning?view=azureml-api-2) | 2026-03-19 | 2026-12-24 |
| [reference-yaml-model](https://learn.microsoft.com/en-us/azure/machine-learning/reference-yaml-model?view=azureml-api-2) | 2026-05-12 | 2026-12-24 |
| [reference-yaml-endpoint-online](https://learn.microsoft.com/en-us/azure/machine-learning/reference-yaml-endpoint-online?view=azureml-api-2) | 2023-11-15 | 2026-12-24 |
| [reference-yaml-environment](https://learn.microsoft.com/en-us/azure/machine-learning/reference-yaml-environment?view=azureml-api-2) | 2022-03-31 | 2026-12-24 |
| [how-to-use-environments](https://learn.microsoft.com/en-us/azure/machine-learning/how-to-use-environments?view=azureml-api-2) | 2026-03-18 | 2026-12-24 |
| [how-to-deploy-managed-online-endpoints](https://learn.microsoft.com/en-us/azure/machine-learning/how-to-deploy-managed-online-endpoints?view=azureml-api-2) | 2026-03-26 | 2026-12-24 |
| [how-to-manage-workspace](https://learn.microsoft.com/en-us/azure/machine-learning/how-to-manage-workspace?view=azureml-api-2) | 2026-01-28 | 2026-12-24 |
| [reference-yaml-workspace](https://learn.microsoft.com/en-us/azure/machine-learning/reference-yaml-workspace?view=azureml-api-2) | 2021-10-21 | 2026-12-24 |
| [how-to-manage-registries](https://learn.microsoft.com/en-us/azure/machine-learning/how-to-manage-registries?view=azureml-api-2) | 2026-01-28 | 2026-12-24 |
| [reference-yaml-registry](https://learn.microsoft.com/en-us/azure/machine-learning/reference-yaml-registry?view=azureml-api-2) | 2024-04-29 | 2026-12-24 |
| [concept-online-deployment-model-specification](https://learn.microsoft.com/en-us/azure/machine-learning/concept-online-deployment-model-specification?view=azureml-api-2) | 2025-11-13 | 2026-12-24 |
| [how-to-secure-online-endpoint](https://learn.microsoft.com/en-us/azure/machine-learning/how-to-secure-online-endpoint?view=azureml-api-2) | 2026-10-13 | 2026-12-24 |
| [how-to-troubleshoot-online-endpoints](https://learn.microsoft.com/en-us/azure/machine-learning/how-to-troubleshoot-online-endpoints?view=azureml-api-2) | 2025-10-06 | 2026-12-24 |
| [how-to-assign-roles](https://learn.microsoft.com/en-us/azure/machine-learning/how-to-assign-roles?view=azureml-api-2) | 2026-01-08 | 2026-12-24 |
| [how-to-monitor-online-endpoints](https://learn.microsoft.com/en-us/azure/machine-learning/how-to-monitor-online-endpoints?view=azureml-api-2) | 2026-02-05 | 2026-12-24 |
| [concept-plan-manage-cost](https://learn.microsoft.com/en-us/azure/machine-learning/concept-plan-manage-cost?view=azureml-api-2) | 2026-03-11 | 2026-12-24 |
| [how-to-view-online-endpoints-costs](https://learn.microsoft.com/en-us/azure/machine-learning/how-to-view-online-endpoints-costs?view=azureml-api-2) | 2025-11-14 | 2026-12-24 |
| [ml model](https://learn.microsoft.com/en-us/cli/azure/ml/model?view=azure-cli-latest) | 2026-09-01 | 2026-12-24 |
| [ml online endpoint](https://learn.microsoft.com/en-us/cli/azure/ml/online-endpoint?view=azure-cli-latest) | 2026-09-01 | 2026-12-24 |
| [ml online deployment](https://learn.microsoft.com/en-us/cli/azure/ml/online-deployment?view=azure-cli-latest) | 2026-09-01 | 2026-12-24 |
| [ml workspace](https://learn.microsoft.com/en-us/cli/azure/ml/workspace?view=azure-cli-latest) | 2026-09-01 | 2026-12-24 |
| [ml registry](https://learn.microsoft.com/en-us/cli/azure/ml/registry?view=azure-cli-latest) | 2026-09-01 | 2026-12-24 |
| [ml compute](https://learn.microsoft.com/en-us/cli/azure/ml/compute?view=azure-cli-latest) | 2026-09-01 | 2026-12-24 |
| [keyvault](https://learn.microsoft.com/en-us/cli/azure/keyvault?view=azure-cli-latest) | 2026-09-01 | 2026-12-24 |
| [monitor log analytics workspace](https://learn.microsoft.com/en-us/cli/azure/monitor/log-analytics/workspace?view=azure-cli-latest) | 2026-11-06 | 2026-12-24 |
| [group](https://learn.microsoft.com/en-us/cli/azure/group?view=azure-cli-latest) | 2026-08-20 | 2026-12-24 |
| [resource](https://learn.microsoft.com/en-us/cli/azure/resource?view=azure-cli-latest) | 2026-08-20 | 2026-12-24 |
| [manage-resource-groups-cli](https://learn.microsoft.com/en-us/azure/azure-resource-manager/management/manage-resource-groups-cli) | 2026-02-27 | 2026-12-24 |
| [resource-providers-and-types](https://learn.microsoft.com/en-us/azure/azure-resource-manager/management/resource-providers-and-types) | 2026-02-27 | 2026-12-24 |
| [overview](https://learn.microsoft.com/en-us/azure/azure-resource-manager/bicep/overview) | 2026-12-07 | 2026-12-24 |
| [soft-delete-overview](https://learn.microsoft.com/en-us/azure/key-vault/general/soft-delete-overview) | 2026-04-10 | 2026-12-24 |
| [delete-workspace](https://learn.microsoft.com/en-us/azure/azure-monitor/logs/delete-workspace) | 2026-10-28 | 2026-12-24 |
| [connect-from-azure-openid-connect](https://learn.microsoft.com/en-us/azure/developer/github/connect-from-azure-openid-connect) | 2024-07-01 | 2026-12-24 |
| [ai-machine-learning](https://learn.microsoft.com/en-us/azure/role-based-access-control/permissions/ai-machine-learning) | 2026-07-01 | 2026-12-24 |
| [ai-machine-learning](https://learn.microsoft.com/en-us/azure/role-based-access-control/built-in-roles/ai-machine-learning) | 2026-07-01 | 2026-12-24 |
| [containers](https://learn.microsoft.com/en-us/azure/role-based-access-control/built-in-roles/containers) | 2026-07-01 | 2026-12-24 |
| [storage](https://learn.microsoft.com/en-us/azure/role-based-access-control/built-in-roles/storage) | 2026-07-01 | 2026-12-24 |
| [identity](https://learn.microsoft.com/en-us/azure/role-based-access-control/built-in-roles/identity) | 2026-07-01 | 2026-12-24 |
| [container-registry-skus](https://learn.microsoft.com/en-us/azure/container-registry/container-registry-skus) | 2026-10-15 | 2026-12-24 |
| [tutorial-acm-create-budgets](https://learn.microsoft.com/en-us/azure/cost-management-billing/costs/tutorial-acm-create-budgets) | 2025-06-26 | 2026-12-24 |
| [azure-retail-prices](https://learn.microsoft.com/en-us/rest/api/cost-management/retail-prices/azure-retail-prices) | 2024-08-06 | 2026-12-24 |
| [storageaccounts](https://learn.microsoft.com/en-us/azure/templates/microsoft.storage/storageaccounts) | 2024-12-09 | 2026-12-24 |
| [vaults](https://learn.microsoft.com/en-us/azure/templates/microsoft.keyvault/vaults) | 2024-12-09 | 2026-12-24 |
| [registries](https://learn.microsoft.com/en-us/azure/templates/microsoft.containerregistry/registries) | 2024-12-09 | 2026-12-24 |
| [components](https://learn.microsoft.com/en-us/azure/templates/microsoft.insights/components) | 2024-12-09 | 2026-12-24 |
| [workspaces](https://learn.microsoft.com/en-us/azure/templates/microsoft.operationalinsights/workspaces) | 2024-12-09 | 2026-12-24 |
| [userassignedidentities](https://learn.microsoft.com/en-us/azure/templates/microsoft.managedidentity/userassignedidentities) | 2024-12-09 | 2026-12-24 |

## Offline verification

All paths below are relative to
`/home/node/projects/DenialGuard/artifacts/milestone-6a-azure/`.

| Check | Result and evidence |
| --- | --- |
| Repository dependencies | Accepted `uv sync --locked --python 3.11.18 --extra tracking --group dev` completed with no Azure packages, `repo-sync.log`. |
| Repository suite | 431 tests and 7 subtests passed across four concurrent groups with `OMP_NUM_THREADS=1`, `tests-1.log` through `tests-4.log`. |
| Inference lock | Exact binary wheels installed in a fresh external Python 3.11.18 environment and `pip check` reported no broken requirements, `inference-final-install.log`. |
| YAML and ARM | All seven Azure ML definitions loaded under SDK 1.36.0 and the extension's SDK 1.34.1 with no login. The example GitHub YAML parsed with full action SHAs and disabled defaults. Bicep 0.50.24 compiled six resource types. See `yaml-validation.log`, `cli-sdk-validation-final.log`, `bicep-validation.log` and `demo-dependencies.arm.json`. |
| Local stub | Health, successful scoring, version and lookup consistency, probability bounds, ordered factors, unseen category, repeatability, malformed-input responses, and generic HTTP 500 errors passed at loopback port 58741. Smoke claim markers were absent from logs. See `local-smoke.log` and `local-server.log`. |
| Worker A model | The unchanged version 3 package from commit `c60abe0af1bb925a7cc5546afb2879347b23fc99` passed the contract smoke after checking its separately recorded package-manifest digest. See `real-smoke.log`, `real-server.log` and `real-package-inventory.sha256`. |
| Operator safeguards | Fake `az` tests assert that each default plan and mismatched confirmation invokes no CLI commands, and exercise first rollback and tagged vault teardown. |
| Public metadata | Price responses and filters in `prices-*.json` and `prices-*.url`, with public source captures under `sources/`. |

No Azure login, resource creation, cloud image build, deployment, role
assignment, GitHub activation or credential creation was performed. Actual
subscription cost and quota, cloud identity and network permissions, live
gateway behavior, and cloud setup and teardown remain unverified.
