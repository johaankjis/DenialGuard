"""Plan or perform a scoped DenialGuard Azure ML release or teardown."""

import argparse
from dataclasses import dataclass
from datetime import date
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from tempfile import TemporaryDirectory
import time
from urllib.parse import urlsplit
from uuid import UUID

from scoring.dg_package_integrity import verify_inventory


HERE = Path(__file__).resolve().parent
MODEL_NAME = "denialguard-xgboost-calibrated"
ENV_NAME = "denialguard-cpu"
TAGS = {"denialguard-project": "milestone-6a"}
MIN_CANARY_SECONDS = 300
MIN_HOLD_SECONDS = 600
PLANS = {
    "stage": "Verify package and target state, register and redownload the explicit model version, "
             "then create the zero-traffic deployment and smoke it directly.",
    "shift": "Check current traffic, versions and health before the selected traffic step.",
    "rollback": "Restore prior traffic, or set traffic to zero and delete the first deployment.",
    "cleanup": "Inventory the tagged demo resources, delete them in dependency order, "
               "and verify active and soft-deleted resources by listing.",
}


class Refused(RuntimeError):
    pass


def require(condition, message):
    if not condition:
        raise Refused(message)


def valid_name(value):
    require(
        re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.()-]{0,89}", value)
        and not value.lower().startswith(("replace", "placeholder", "your", "example", "changeme", "todo"))
        and value != "none",
        "Expected an actual Azure resource name",
    )
    return value


def iso_date(value):
    return date.fromisoformat(value).isoformat()


def valid_version(value):
    require(re.fullmatch(r"[1-9][0-9]{0,14}", value), "Expected an explicit numeric asset version")
    return value


@dataclass(frozen=True)
class Target:
    subscription: str
    group: str
    workspace: str
    endpoint: str

    @classmethod
    def from_args(cls, args):
        subscription = str(UUID(args.subscription))
        require(UUID(subscription).int not in (0, (1 << 128) - 1), "Expected an actual subscription ID")
        require(re.fullmatch(r"[a-z][a-z0-9-]{1,30}[a-z0-9]", args.endpoint), "Invalid endpoint name")
        return cls(subscription, *(valid_name(value) for value in (args.group, args.workspace, args.endpoint)))

    @property
    def confirmation(self):
        return f"{self.subscription} {self.group} {self.workspace} {self.endpoint}"

    @property
    def group_id(self):
        return f"/subscriptions/{self.subscription}/resourceGroups/{self.group}"

    def az(self, *command, scope="workspace", output=True, external_artifacts=False):
        args = ["az", *map(str, command), "--subscription", self.subscription, "--only-show-errors"]
        if scope in ("group", "workspace"):
            args.extend(["--resource-group", self.group])
        if scope == "workspace":
            args.extend(["--workspace-name", self.workspace])
        args.extend(["--output", "json" if output else "none"])
        env = {**os.environ, "AZUREML_ALLOW_EXTERNAL_ARTIFACT_PATHS": "true"} if external_artifacts else None
        result = subprocess.run(args, capture_output=True, text=True, check=False, env=env)
        if result.returncode:
            # Azure stderr can contain a SAS URL or authentication material.
            raise Refused(f"Azure CLI command failed ({result.returncode}): {' '.join(command[:3])}")
        return json.loads(result.stdout) if output else None

    def endpoints(self):
        return self.az("ml", "online-endpoint", "list")

    def deployments(self):
        return self.az("ml", "online-deployment", "list", "--endpoint-name", self.endpoint)

    def state(self):
        endpoints = self.endpoints()
        matches = [item for item in endpoints if item["name"] == self.endpoint]
        require(len(matches) == 1, "Expected the named managed online endpoint")
        endpoint = matches[0]
        require(endpoint.get("auth_mode") == "aad_token", "Expected Microsoft Entra endpoint authentication")
        require(endpoint.get("tags", {}).get("denialguard-project") == "milestone-6a",
                "Endpoint is missing the DenialGuard project tag")
        require(endpoint.get("provisioning_state") == "Succeeded", "Endpoint is not ready")
        deployments = {item["name"]: item for item in self.deployments()}
        traffic = {name: weight for name, weight in (endpoint.get("traffic") or {}).items() if weight}
        return endpoint, deployments, traffic

    def set_traffic(self, weights):
        traffic = " ".join(f"{name}={weight}" for name, weight in weights.items())
        self.az("ml", "online-endpoint", "update", "--name", self.endpoint, "--traffic", traffic, output=False)
        _, _, actual = self.state()
        require(actual == {name: weight for name, weight in weights.items() if weight},
                "Azure did not report the requested traffic")

    def delete_deployment(self, deployment):
        self.az("ml", "online-deployment", "delete", "--endpoint-name", self.endpoint,
                "--name", deployment, "--yes", output=False)
        require(all(row["name"] != deployment for row in self.deployments()), "Deployment is still listed")


def other(slot):
    return "green" if slot == "blue" else "blue"


def check_deployment(deployments, slot, version):
    deployment = deployments.get(slot, {})
    model = deployment.get("model", "")
    references = (
        f"azureml:{MODEL_NAME}:{version}",
        f"/models/{MODEL_NAME}/versions/{version}",
    )
    require(
        deployment.get("provisioning_state") == "Succeeded"
        and isinstance(model, str)
        and (model == references[0] or model.endswith(references[1])),
        f"Deployment {slot} is not ready on the expected model version",
    )


def record_role(target, version, role):
    target.az("ml", "model", "update", "--name", MODEL_NAME, "--version", version,
              "--set", f"tags.denialguard-role={role}", output=False)


def smoke_remote(target, endpoint, slot, version, *, lookup_as_of=None, canary_lookups=None):
    sys.path.insert(0, str(HERE.parent / "local"))
    from smoke import claim_body, claim_on, predict, smoke, validate_prediction

    url = endpoint.get("scoring_uri", "")
    uri = urlsplit(url)
    require(uri.scheme == "https" and uri.hostname and uri.hostname.endswith(".inference.ml.azure.com")
            and uri.path == "/score", "Expected the published Azure public-cloud scoring URI")
    token = target.az("account", "get-access-token", "--resource", "https://ml.azure.com", scope="subscription")
    token = token["accessToken"]
    if canary_lookups:
        # The newer lookup date is current for the candidate and at worst stale for the previous model.
        body = claim_body(claim_on(max(canary_lookups.values())))
        seen = set()
        for _ in range(80):
            rows = predict(url, body, token=token)
            version_seen = rows[0]["model_version"]
            require(len(rows) == 1 and version_seen in canary_lookups, "Unexpected canary model version")
            validate_prediction(rows[0], version_seen, canary_lookups[version_seen])
            seen.add(version_seen)
            if seen == set(canary_lookups):
                return
        raise Refused("Routed canary did not serve both versions during the bounded sample")
    smoke(url, version, deployment=slot, token=token, lookup_as_of=lookup_as_of)


def stage(target, args):
    slot, previous = args.deployment, other(args.deployment)
    model = args.model.resolve(strict=True)
    code = args.scoring_dir.resolve(strict=True)
    require({file.name for file in code.iterdir()} == {"score.py", "dg_package_integrity.py", "model-inventory.json"}
            and all(file.is_file() and not file.is_symlink() for file in code.iterdir()),
            "Expected the isolated, prepared scoring code bundle")
    for name in ("score.py", "dg_package_integrity.py"):
        require((code / name).read_bytes() == (HERE / "scoring" / name).read_bytes(),
                "The prepared scoring code differs from the reviewed checkout")
    inventory = code / "model-inventory.json"
    verify_inventory(model, inventory, args.inventory_sha256)

    candidates = [
        row for row in target.az("ml", "model", "list", "--name", MODEL_NAME)
        if str(row["version"]) == args.version
    ]
    require(
        not candidates or (len(candidates) == 1
        and candidates[0].get("tags", {}).get("denialguard-inventory-sha256") == args.inventory_sha256),
        "The explicit model version already exists with a different inventory digest",
    )
    environments = target.az("ml", "environment", "list", "--name", ENV_NAME)
    require(any(str(item["version"]) == args.environment_version for item in environments),
            "The explicit inference environment version must already exist")
    matches = [item for item in target.endpoints() if item["name"] == target.endpoint]
    if not matches:
        require(not args.previous_version and slot == "blue", "Only the first blue release can create an endpoint")
        target.az("ml", "online-endpoint", "create", "--file", HERE / "endpoint.yml", "--set",
                  f"name={target.endpoint}", f"identity.user_assigned_identities[0].resource_id={args.identity}",
                  output=False)

    endpoint, deployments, weights = target.state()
    identities = endpoint.get("identity", {}).get("user_assigned_identities", [])
    require([item.get("resource_id", "").casefold() for item in identities] == [args.identity.casefold()],
            "The endpoint uses a different managed identity")
    expected = {previous: 100} if args.previous_version else {}
    require(weights == expected and set(deployments).difference({slot}) == set(expected),
            "Live state does not match the specified release phase")
    if args.previous_version:
        check_deployment(deployments, previous, args.previous_version)
    if slot in deployments:
        check_deployment(deployments, slot, args.version)
        require(deployments[slot].get("environment_variables", {}).get("DENIALGUARD_INVENTORY_SHA256")
                == args.inventory_sha256, "The staged deployment pins a different digest")

    if not candidates:
        target.az("ml", "model", "create", "--file", HERE / "model.yml", "--version", args.version, "--set",
                  f"path={model}", f"tags.denialguard-inventory-sha256={args.inventory_sha256}",
                  output=False, external_artifacts=True)
    with TemporaryDirectory(prefix="denialguard-model-download-") as temporary:
        target.az("ml", "model", "download", "--name", MODEL_NAME, "--version", args.version,
                  "--download-path", temporary, output=False)
        descriptors = list(Path(temporary).rglob("MLmodel"))
        require(len(descriptors) == 1, "Expected one MLflow model in the registry download")
        verify_inventory(descriptors[0].parent, inventory, args.inventory_sha256)

    if slot not in deployments:
        _, current, weights = target.state()
        require(set(current) == set(deployments) and weights == expected, "Endpoint state changed during staging")
        target.az("ml", "online-deployment", "create", "--file", HERE / f"{slot}.yml", "--set",
                  f"endpoint_name={target.endpoint}", f"model=azureml:{MODEL_NAME}:{args.version}",
                  f"environment=azureml:{ENV_NAME}:{args.environment_version}",
                  f"code_configuration.code={code}",
                  f"environment_variables.DENIALGUARD_INVENTORY_SHA256={args.inventory_sha256}",
                  output=False, external_artifacts=True)
    endpoint, deployments, weights = target.state()
    require(weights == expected, "Staging changed endpoint traffic")
    check_deployment(deployments, slot, args.version)
    smoke_remote(target, endpoint, slot, args.version, lookup_as_of=args.lookup_as_of)


def rollout_checkpoint(target, args):
    return {
        "target": target.confirmation,
        "deployment": args.deployment,
        "version": args.version,
        "previous_version": args.previous_version,
    }


def record_step(target, args):
    checkpoint = rollout_checkpoint(target, args)
    checkpoint.update({"step": args.step, "time": time.time()})
    atomic_write(args.state, checkpoint)


def wait_elapsed(target, args, prior_step, minimum_seconds):
    checkpoint = json.loads(args.state.read_bytes())
    require(all(checkpoint.get(key) == value for key, value in rollout_checkpoint(target, args).items())
            and checkpoint.get("step") == prior_step
            and time.time() - checkpoint["time"] >= minimum_seconds,
            f"Expected an elapsed {minimum_seconds}-second hold after {prior_step} for this release")


def atomic_write(path, payload):
    with TemporaryDirectory(prefix=".denialguard-", dir=path.parent) as directory:
        temporary = Path(directory) / "state.json"
        temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        temporary.replace(path)


def shift(target, args):
    slot, previous = args.deployment, other(args.deployment)
    endpoint, deployments, traffic = target.state()
    check_deployment(deployments, slot, args.version)
    if args.step == "first":
        require(set(deployments) == {"blue"} and traffic == {}, "Expected only blue at zero traffic")
        smoke_remote(target, endpoint, slot, args.version, lookup_as_of=args.lookup_as_of)
        target.set_traffic({"blue": 100})
        smoke_remote(target, endpoint, None, args.version, lookup_as_of=args.lookup_as_of)
        record_role(target, args.version, "champion")
        return

    require(set(deployments) == {slot, previous}, "Expected both rollout deployments")
    check_deployment(deployments, previous, args.previous_version)
    if args.step == "canary":
        require(traffic == {previous: 100}, "Expected all traffic on the previous deployment")
        smoke_remote(target, endpoint, slot, args.version, lookup_as_of=args.lookup_as_of)
        target.set_traffic({previous: 90, slot: 10})
        record_step(target, args)
    elif args.step == "promote":
        require(traffic == {previous: 90, slot: 10}, "Expected the 90/10 canary")
        wait_elapsed(target, args, "canary", MIN_CANARY_SECONDS)
        smoke_remote(target, endpoint, slot, args.version, lookup_as_of=args.lookup_as_of)
        smoke_remote(target, endpoint, previous, args.previous_version,
                     lookup_as_of=args.previous_lookup_as_of)
        smoke_remote(target, endpoint, None, args.version, canary_lookups={
            args.version: args.lookup_as_of, args.previous_version: args.previous_lookup_as_of,
        })
        require(target.state()[2] == traffic, "Traffic changed during canary checks")
        target.set_traffic({previous: 0, slot: 100})
        record_step(target, args)
        smoke_remote(target, endpoint, None, args.version, lookup_as_of=args.lookup_as_of)
        record_role(target, args.version, "champion")
        record_role(target, args.previous_version, "previous-champion")
    else:
        require(traffic == {slot: 100}, "Expected all traffic on the new deployment")
        wait_elapsed(target, args, "promote", MIN_HOLD_SECONDS)
        smoke_remote(target, endpoint, None, args.version, lookup_as_of=args.lookup_as_of)
        require(target.state()[2] == traffic, "Traffic changed during hold checks")
        target.delete_deployment(previous)


def rollback(target, args):
    slot, previous = args.deployment, other(args.deployment)
    endpoint, deployments, traffic = target.state()
    if not args.previous_version:
        if not deployments and not traffic:
            return
        require(set(deployments) == {"blue"} and traffic in ({}, {"blue": 100})
                and deployments["blue"].get("model", "").endswith(
                    (f":{MODEL_NAME}:{args.version}", f"/models/{MODEL_NAME}/versions/{args.version}")
                ), "Expected only the requested first blue deployment")
        target.set_traffic({"blue": 0})
        target.delete_deployment("blue")
        record_role(target, args.version, "rolled-back")
        return
    require(set(deployments) == {slot, previous}
            and traffic in ({previous: 100}, {previous: 90, slot: 10}, {slot: 100}),
            "Current traffic does not match this rollout")
    check_deployment(deployments, previous, args.previous_version)
    smoke_remote(target, endpoint, previous, args.previous_version,
                 lookup_as_of=args.previous_lookup_as_of)
    target.set_traffic({previous: 100, slot: 0})
    smoke_remote(target, endpoint, None, args.previous_version,
                 lookup_as_of=args.previous_lookup_as_of)
    record_role(target, args.previous_version, "champion")
    record_role(target, args.version, "rolled-back")


RESOURCE_TYPES = {
    "microsoft.machinelearningservices/workspaces": "workspace",
    "microsoft.machinelearningservices/registries": "registry",
    "microsoft.insights/components": "insights",
    "microsoft.operationalinsights/workspaces": "logs",
    "microsoft.containerregistry/registries": "acr",
    "microsoft.storage/storageaccounts": "storage",
    "microsoft.keyvault/vaults": "vault",
    "microsoft.managedidentity/userassignedidentities": "identity",
}


def owned_resources(target, resources):
    found = {}
    for resource in resources:
        kind = RESOURCE_TYPES.get(resource["type"].lower())
        tags = resource.get("tags") or {}
        if not (tags.get("denialguard-project") == "milestone-6a"
                and tags.get("denialguard-workspace") == target.workspace):
            continue
        require(kind and kind not in found, "Unknown or duplicate resource in tagged cleanup inventory")
        require(resource["id"].lower().startswith(target.group_id.lower() + "/providers/"),
                "Cleanup resource is outside the confirmed resource group")
        found[kind] = {key: resource[key] for key in ("id", "name", "location")}
    require("workspace" not in found or found["workspace"]["name"] == target.workspace,
            "The tagged workspace name does not match the confirmed workspace")
    return found


def check_saved_inventory(target, inventory):
    selectors = {kind: provider_type for provider_type, kind in RESOURCE_TYPES.items()}
    for kind, row in inventory.items():
        require(kind in selectors, "Unknown resource type in saved cleanup inventory")
        name = valid_name(row["name"])
        expected = f"{target.group_id}/providers/{selectors[kind]}/{name}"
        require(row["id"].casefold() == expected.casefold()
                and (kind != "workspace" or name == target.workspace),
                "Saved cleanup inventory references a resource outside the confirmed target")


def check_cleanup_dependencies(target, inventory):
    if "workspace" not in inventory:
        return
    workspace = target.az("ml", "workspace", "show", "--name", target.workspace, scope="group")
    for property_name, kind in (
        ("storage_account", "storage"), ("container_registry", "acr"),
        ("key_vault", "vault"), ("application_insights", "insights"),
    ):
        actual = workspace.get(property_name)
        expected = inventory.get(kind, {}).get("id")
        require(isinstance(actual, str) and expected and actual.lower() == expected.lower(),
                f"Workspace {kind} is missing from the tagged, dedicated inventory")
    logs = target.az("resource", "show", "--ids", inventory["insights"]["id"], scope="subscription")
    log_id = logs["properties"].get("WorkspaceResourceId")
    require(isinstance(log_id, str) and "logs" in inventory and log_id.lower() == inventory["logs"]["id"].lower(),
            "Application Insights is not linked to the tagged Log Analytics workspace")
    require(all(item["name"] == target.endpoint for item in target.endpoints()),
            "Cleanup refuses a workspace that contains another online endpoint")
    for kind in ("compute", "batch-endpoint"):
        require(not target.az("ml", kind, "list"), f"Cleanup refuses a workspace containing {kind} resources")


def delete_workspace(target):
    endpoints = target.endpoints()
    if endpoints:
        require(len(endpoints) == 1 and endpoints[0]["name"] == target.endpoint
                and endpoints[0].get("tags", {}).get("denialguard-project") == "milestone-6a",
                "Cleanup inventory contains an unexpected endpoint")
        traffic = endpoints[0].get("traffic") or {}
        if traffic:
            target.az("ml", "online-endpoint", "update", "--name", target.endpoint, "--traffic",
                      " ".join(f"{slot}=0" for slot in traffic), output=False)
            require(not any(weight for item in target.endpoints() for weight in (item.get("traffic") or {}).values()),
                    "The endpoint still routes traffic")
        for deployment in target.deployments():
            target.delete_deployment(deployment["name"])
        target.az("ml", "online-endpoint", "delete", "--name", target.endpoint, "--yes", output=False)
        require(not target.endpoints(), "Online endpoint is still listed")
    target.az("ml", "workspace", "delete", "--name", target.workspace,
              "--permanently-delete", "--yes", scope="group", output=False)


def deleted_vault(target, vault):
    results = target.az("keyvault", "list-deleted", scope="subscription")
    return next((item for item in results
                 if (item.get("properties", {}).get("vaultId") or "").lower() == vault["id"].lower()), None)


def cleanup(target, args):
    groups = target.az("group", "list", scope="subscription")
    group = next((row for row in groups if row["name"].casefold() == target.group.casefold()), None)
    resources = target.az("resource", "list", scope="group") if group else []
    active = owned_resources(target, resources)
    known_ids = {row["id"].lower() for row in active.values()}
    group_tags = (group.get("tags") or {}) if group else {}
    project_group = (group_tags.get("denialguard-created") == "true"
                     and group_tags.get("denialguard-project") == "milestone-6a"
                     and group_tags.get("denialguard-workspace") == target.workspace)
    # CLI resource listing can omit tags for a nested asset. Refuse workspace deletion
    # when it would implicitly remove resources outside the dedicated scope.
    if "workspace" in active:
        check_cleanup_dependencies(target, active)

    if args.state.exists():
        saved = json.loads(args.state.read_bytes())
        require(saved.get("target") == target.confirmation, "Cleanup inventory belongs to another target")
        inventory = saved["resources"]
        check_saved_inventory(target, inventory)
        registry_group = saved.get("registry_group")
        require(all(inventory.get(kind) == row for kind, row in active.items()),
                "Active cleanup resources differ from the recorded inventory")
        all_ids = {row["id"].lower() for row in resources}
        require(not any(row["id"].lower() in all_ids - known_ids for row in inventory.values()),
                "A previously inventoried resource no longer has its ownership tags")
    else:
        require(active or (project_group and not resources),
                "No tagged demo resources found. An existing cleanup inventory is needed for retries.")
        inventory = active
        registry_group = None
        if "registry" in active:
            registry = target.az("ml", "registry", "show", "--name", active["registry"]["name"], scope="group")
            registry_group = registry.get("managed_resource_group")
            require(registry_group, "Could not inventory the Azure ML registry's managed resource group")
        atomic_write(args.state, {
            "target": target.confirmation, "resources": inventory, "registry_group": registry_group,
        })

    if "workspace" in active:
        delete_workspace(target)
    if "registry" in active:
        target.az("ml", "registry", "delete", "--name", active["registry"]["name"],
                  scope="group", output=False)
        registries = target.az("ml", "registry", "list", scope="group")
        require(all(row["name"] != active["registry"]["name"] for row in registries), "Registry is still listed")

    for kind in ("insights", "acr", "storage", "vault", "identity"):
        if kind in active:
            target.az("resource", "delete", "--ids", active[kind]["id"], scope="subscription", output=False)
    if "logs" in active:
        target.az("monitor", "log-analytics", "workspace", "delete", "--workspace-name", active["logs"]["name"],
                  "--force", "true", "--yes", scope="group", output=False)

    if "vault" in inventory:
        vault = inventory["vault"]
        deleted = deleted_vault(target, vault)
        if deleted:
            require(not deleted["properties"].get("purgeProtectionEnabled"), "Vault is purge-protected")
            target.az("keyvault", "purge", "--name", vault["name"], "--location", vault["location"],
                      scope="subscription", output=False)
            require(not deleted_vault(target, vault), "Soft-deleted Key Vault is still listed")

    remaining = target.az("resource", "list", scope="group") if group else []
    inventory_ids = {row["id"].lower() for row in inventory.values()}
    require(not inventory_ids.intersection(row["id"].lower() for row in remaining),
            "One or more inventoried resources are still listed")
    if group and "logs" in inventory:
        deleted_logs = target.az("monitor", "log-analytics", "workspace", "list-deleted-workspaces", scope="group")
        require(all(row["name"].lower() != inventory["logs"]["name"].lower() for row in deleted_logs),
                "A soft-deleted Log Analytics workspace is still listed")
    if registry_group:
        managed_group_name = registry_group.rstrip("/").rsplit("/", 1)[-1]
        require(all(row["name"].casefold() != managed_group_name.casefold()
                    for row in target.az("group", "list", scope="subscription")),
                "Azure ML registry's service-managed resource group is still listed")

    if project_group:
        require(not remaining, "Project-created group still contains other resources: "
                + ", ".join(sorted(f"{row['type']}/{row['name']}" for row in remaining)))
        target.az("group", "delete", "--name", target.group, "--yes", scope="subscription", output=False)
        groups = target.az("group", "list", scope="subscription")
        require(all(row["name"].casefold() != target.group.casefold() for row in groups),
                "Resource group is still listed")
    print("Cleanup verified by resource listings")


def arguments(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    choices = parser.add_subparsers(dest="operation", required=True)
    for name, handler in (("stage", stage), ("shift", shift), ("rollback", rollback), ("cleanup", cleanup)):
        command = choices.add_parser(name, help=PLANS[name])
        command.set_defaults(handler=handler)
        for key in ("subscription", "group", "workspace", "endpoint"):
            command.add_argument(f"--{key}", required=True)
        command.add_argument("--execute", action="store_true")
        command.add_argument("--confirm", help="Type subscription ID, group, workspace and endpoint separated by spaces")
        if name != "cleanup":
            command.add_argument("--deployment", choices=("blue", "green"), required=True)
            command.add_argument("--version", required=True)
            command.add_argument("--previous-version")
            command.add_argument("--lookup-as-of", type=iso_date, default="2025-07-03")
        if name in ("shift", "rollback"):
            command.add_argument("--previous-lookup-as-of", type=iso_date)
        if name in ("shift", "cleanup"):
            command.add_argument("--state", type=Path)
        if name == "stage":
            for key in ("model", "scoring-dir"):
                command.add_argument(f"--{key}", type=Path, required=True)
            for key in ("environment-version", "inventory-sha256", "identity"):
                command.add_argument(f"--{key}", required=True)
        if name == "shift":
            command.add_argument("--step", choices=("first", "canary", "promote", "retire"), required=True)
    return parser.parse_args(argv)


def main(argv=None):
    args = arguments(argv)
    try:
        target = Target.from_args(args)
        if args.operation != "cleanup":
            valid_version(args.version)
            if args.previous_version:
                require(valid_version(args.previous_version) != args.version, "Previous and new model versions must differ")
            else:
                require(args.deployment == "blue", "The first deployment must be blue")
        if args.operation in ("shift", "rollback"):
            # Each model version carries its own lookup date, and a wrong one would block a rollback.
            require(bool(args.previous_version) == bool(args.previous_lookup_as_of),
                    "Give --previous-version and --previous-lookup-as-of together")
        if args.operation == "stage":
            valid_version(args.environment_version)
            identity_base = target.group_id + "/providers/Microsoft.ManagedIdentity/userAssignedIdentities/"
            require(args.identity.lower().startswith(identity_base.lower()), "Endpoint identity must be in the target group")
            valid_name(args.identity[len(identity_base):])
            require(re.fullmatch(r"[0-9a-f]{64}", args.inventory_sha256), "Expected the reviewed inventory digest")
        if args.operation == "shift":
            if args.step == "first":
                require(not args.previous_version, "The first promotion has no previous deployment")
            else:
                require(args.previous_version and args.state, "This rollout step requires the previous version and state file")
        if args.operation == "cleanup":
            require(args.state, "Supply a cleanup inventory path with --state")
        print(f"{args.operation} target {target.confirmation}")
        print(PLANS[args.operation])
        if args.operation != "cleanup":
            print(f"Deployment {args.deployment}, model version {args.version}, previous version {args.previous_version or 'none'}")
        if args.operation == "stage":
            print(f"Environment {ENV_NAME}:{args.environment_version}, inventory {args.inventory_sha256}")
        if args.operation == "shift":
            print(f"Traffic step {args.step}")
        if not args.execute:
            print("Plan only. To execute, pass --execute and the exact target with --confirm.")
            return 0
        require(args.confirm == target.confirmation, "Typed confirmation does not match the exact target")
        args.handler(target, args)
    except (ValueError, TypeError, OSError, KeyError, Refused, RuntimeError) as error:
        print(f"Operation stopped. {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
