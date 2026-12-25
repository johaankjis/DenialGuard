"""Azure ML entry point for the DenialGuard MLflow model."""

from importlib import import_module
import json
import logging
import os
from pathlib import Path
import sys

from azureml_inference_server_http.api.aml_request import rawhttp
from azureml_inference_server_http.api.aml_response import AMLResponse
import mlflow.pyfunc
import numpy as np
import pandas as pd
from werkzeug.exceptions import BadRequest

from dg_package_integrity import verify_inventory


LOGGER = logging.getLogger(__name__)
MAX_BODY_BYTES = 1024 * 1024
_model = None
_contract = None


def init():
    global _model, _contract
    _model = _contract = None
    root = Path(os.environ["AZUREML_MODEL_DIR"])
    descriptors = list(root.rglob("MLmodel"))
    if len(descriptors) != 1 or not descriptors[0].is_file():
        raise ValueError("Expected exactly one MLflow model under AZUREML_MODEL_DIR")
    model_dir = descriptors[0].parent.resolve(strict=True)
    verify_inventory(
        model_dir,
        Path(__file__).resolve().with_name("model-inventory.json"),
        os.environ.get("DENIALGUARD_INVENTORY_SHA256", ""),
    )
    if "denialguard" in sys.modules:
        raise RuntimeError("DenialGuard must be imported from the model bundle")
    sys.dont_write_bytecode = True
    model = mlflow.pyfunc.load_model(str(model_dir))
    contract = import_module("denialguard.serving.contract")
    if not Path(contract.__file__).resolve().is_relative_to(model_dir):
        raise RuntimeError("The MLflow model must supply the serving contract")
    _model, _contract = model, contract


def _unique_members(members):
    result = dict(members)
    if len(result) != len(members):
        raise ValueError("Duplicate JSON member")
    return result


def _reject_constant(_):
    raise ValueError("Non-finite JSON constant")


def _parse_json(raw):
    if not isinstance(raw, (str, bytes)):
        if getattr(raw, "mimetype", None) != "application/json":
            raise ValueError("Expected application/json")
        raw = raw.stream.read(MAX_BODY_BYTES + 1)
    if isinstance(raw, str):
        raw = raw.encode("utf-8")
    if len(raw) > MAX_BODY_BYTES:
        raise ValueError("Body is too large")
    return json.loads(
        raw.decode("utf-8"), object_pairs_hook=_unique_members, parse_constant=_reject_constant
    )


def _json_default(value):
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    raise TypeError("Unexpected prediction value type")


def _response(payload, status):
    return AMLResponse(
        json.dumps(payload, allow_nan=False, default=_json_default),
        status,
        response_headers={"Content-Type": "application/json"},
    )


def _invalid(message):
    return _response({"error": {"code": "invalid_request", "message": message}}, 400)


@rawhttp
def run(raw):
    """Accept the split-orient request and return an HTTP JSON response."""
    try:
        try:
            payload = _parse_json(raw)
        except (BadRequest, ValueError, RecursionError):
            return _invalid("The body must be a valid UTF-8 JSON object within 1 MiB")

        try:
            claims = _contract.parse_request(payload)
        except _contract.RequestError as error:
            return _invalid(str(error))

        try:
            predictions = _model.predict(claims)
        except _contract.RequestError as error:
            return _invalid(str(error))

        if (
            not isinstance(predictions, pd.DataFrame)
            or tuple(predictions.columns) != _contract.RESPONSE_COLUMNS
            or len(predictions) != len(claims)
        ):
            raise ValueError("The model returned an invalid prediction table")
        return _response({"predictions": predictions.to_dict(orient="records")}, 200)
    except Exception:
        # Exception messages, tracebacks and reprs can contain submitted values.
        LOGGER.error("DenialGuard scoring failed")
        return _response({"error": {"code": "internal_error", "message": "Scoring failed"}}, 500)
