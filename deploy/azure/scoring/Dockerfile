# Azure ML's Python 3.11 inference image. Its default command, runsvdir /var/runit,
# starts nginx on port 5001 and the azmlinfsrv found first on PATH, so this file
# must not replace CMD.
FROM mcr.microsoft.com/azureml/curated/minimal-py311-inference@sha256:487553bb00944fea6f10740b62a05c4e6a18fa4f5655417b1300607939947534
USER root
COPY requirements.lock /tmp/denialguard-requirements.lock
RUN python -m venv /opt/denialguard \
    && /opt/denialguard/bin/python -m pip install --no-cache-dir --require-hashes --only-binary=:all: -r /tmp/denialguard-requirements.lock \
    && /opt/denialguard/bin/python -m pip check
ENV PATH="/opt/denialguard/bin:${PATH}" PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 \
    GUNICORN_CMD_ARGS="--no-control-socket" SCORING_TIMEOUT_MS=10000
USER dockeruser
