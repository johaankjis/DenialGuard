"""Smoke test the standalone local server with the optional tracking extra."""

import os
import signal
import socket
import subprocess
import time
from contextlib import contextmanager
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

import pytest

LAUNCHER = Path(__file__).resolve().parents[1] / "scripts" / "mlflow_server.sh"


@contextmanager
def running_server(storage, port, log_path):
    uri = f"http://127.0.0.1:{port}"
    with log_path.open("w") as log:
        process = subprocess.Popen(
            [str(LAUNCHER), "--storage-dir", str(storage), "--port", str(port)],
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        try:
            deadline = time.monotonic() + 45
            while process.poll() is None and time.monotonic() < deadline:
                try:
                    with urlopen(f"{uri}/health", timeout=1) as response:
                        if response.read() == b"OK":
                            break
                except (URLError, TimeoutError):
                    time.sleep(0.1)
            else:
                pytest.fail(f"MLflow server failed to start:\n{log_path.read_text()}")
            yield uri
        finally:
            try:
                os.killpg(process.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()


def test_local_tracking_registry_and_artifacts_survive_restart(tmp_path, monkeypatch):
    mlflow = pytest.importorskip("mlflow")
    import numpy as np
    from sklearn.dummy import DummyClassifier

    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]

    storage = tmp_path / "tracking storage"
    model_name = "standalone-smoke-model"
    features = np.array([[1.0], [2.0]])
    expected = np.array([1, 1])
    model = DummyClassifier(strategy="constant", constant=1).fit(features, expected)

    with running_server(storage, port, tmp_path / "startup.log") as uri:
        monkeypatch.setenv("MLFLOW_TRACKING_URI", uri)
        monkeypatch.setenv("MLFLOW_REGISTRY_URI", uri)
        request = Request(f"{uri}/api/2.0/mlflow/experiments/search", headers={"Host": "invalid.example"})
        with pytest.raises(HTTPError) as rejected:
            urlopen(request, timeout=1)
        assert rejected.value.code == 403

        client = mlflow.MlflowClient(tracking_uri=uri, registry_uri=uri)
        experiment_id = client.create_experiment("standalone-smoke")
        with mlflow.start_run(experiment_id=experiment_id) as run:
            run_id = run.info.run_id
            assert run.info.artifact_uri.startswith("mlflow-artifacts:/")
            mlflow.log_text("persistent artifact", "smoke.txt")
            info = mlflow.sklearn.log_model(
                sk_model=model,
                name="dummy",
                signature=mlflow.models.infer_signature(features, expected),
                input_example=features,
            )
        version = mlflow.register_model(info.model_uri, model_name)
        model_uri = f"models:/{model_name}/{version.version}"
        np.testing.assert_array_equal(mlflow.pyfunc.load_model(model_uri).predict(features), expected)

    assert (storage / "tracking.db").is_file()
    assert list((storage / "mlartifacts").rglob("smoke.txt"))

    with running_server(storage, port, tmp_path / "restart.log") as uri:
        client = mlflow.MlflowClient(tracking_uri=uri, registry_uri=uri)
        assert client.get_experiment_by_name("standalone-smoke").experiment_id == experiment_id
        assert client.get_run(run_id).info.status == "FINISHED"
        assert client.get_model_version(model_name, version.version).status == "READY"
        artifact = client.download_artifacts(run_id, "smoke.txt")
        assert Path(artifact).read_text() == "persistent artifact"
        np.testing.assert_array_equal(mlflow.pyfunc.load_model(model_uri).predict(features), expected)
