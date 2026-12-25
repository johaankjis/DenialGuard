"""Launch the pinned azmlinfsrv entry point with a loopback bind."""

import os

from azureml_inference_server_http import amlserver


if __name__ == "__main__":
    # The azmlinfsrv CLI in 1.6.1 does not accept a bind-address flag.
    amlserver.DEFAULT_HOST = "127.0.0.1"
    os.environ.setdefault("GUNICORN_CMD_ARGS", "--no-control-socket")
    os.environ.setdefault("SCORING_TIMEOUT_MS", "10000")
    amlserver.run()
