"""Load the Azure AML definitions locally without credentials or service calls."""

import argparse
import os
from pathlib import Path

from azure.ai.ml import (
    load_environment, load_model, load_online_deployment, load_online_endpoint, load_registry, load_workspace,
)


ROOT = Path(__file__).resolve().parent


def validate(model_dir):
    specifications = (
        ("infra/workspace.yml", load_workspace, {}),
        ("infra/registry.yml", load_registry, {}),
        ("model.yml", load_model, {"params_override": [{"path": str(model_dir)}]}),
        ("environment.yml", load_environment, {}),
        ("endpoint.yml", load_online_endpoint, {}),
        ("blue.yml", load_online_deployment, {}),
        ("green.yml", load_online_deployment, {}),
    )
    for name, loader, kwargs in specifications:
        asset = loader(ROOT / name, **kwargs)
        if loader == load_online_endpoint or loader == load_online_deployment:
            assert not getattr(asset, "traffic", {})
        if loader == load_online_deployment:
            assert asset.instance_count == 1
            assert not asset.app_insights_enabled
            assert len(asset.data_collector.collections) == 4
            assert all(collection.enabled in (False, "false") for collection in asset.data_collector.collections.values())
        print(f"{name} -> {type(asset).__name__} ({asset.name})")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, required=True, help="A local MLflow fixture directory")
    args = parser.parse_args()
    # The explicit fixture lives outside the repository by design.
    os.environ["AZUREML_ALLOW_EXTERNAL_ARTIFACT_PATHS"] = "true"
    validate(args.model_dir.resolve(strict=True))
