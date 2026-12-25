#!/usr/bin/env bash
set -euo pipefail

root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
storage_dir="$root/artifacts/mlflow"
port=5000

usage() {
    echo "Usage: scripts/mlflow_server.sh [--storage-dir DIR] [--port PORT]"
    echo "Defaults: artifacts/mlflow in this checkout and http://127.0.0.1:5000"
}

while (( $# )); do
    case "$1" in
        --help|-h)
            usage
            exit 0
            ;;
        --storage-dir|--port)
            if (( $# < 2 )) || [[ -z "$2" || "$2" == --* ]]; then
                echo "Missing value for $1" >&2
                exit 2
            fi
            if [[ "$1" == --storage-dir ]]; then
                storage_dir="$2"
            else
                port="$2"
            fi
            shift 2
            ;;
        *)
            usage >&2
            exit 2
            ;;
    esac
done

if [[ ! "$port" =~ ^[0-9]{1,5}$ ]] || (( 10#$port < 1 || 10#$port > 65535 )); then
    echo "Port must be an integer from 1 to 65535" >&2
    exit 2
fi
port=$((10#$port))

mkdir -p -- "$storage_dir"
cd -- "$storage_dir"
unset MLFLOW_SERVER_DISABLE_SECURITY_MIDDLEWARE MLFLOW_GUNICORN_OPTS MLFLOW_UVICORN_OPTS
export MLFLOW_DISABLE_TELEMETRY=true
exec uv run --project "$root" --locked --extra tracking mlflow server \
    --host 127.0.0.1 \
    --port "$port" \
    --workers 1 \
    --allowed-hosts "127.0.0.1,127.0.0.1:$port,localhost,localhost:$port" \
    --cors-allowed-origins "http://127.0.0.1:*,http://localhost:*" \
    --backend-store-uri sqlite:///tracking.db \
    --registry-store-uri sqlite:///tracking.db \
    --default-artifact-root mlflow-artifacts:/ \
    --serve-artifacts \
    --artifacts-destination ./mlartifacts
