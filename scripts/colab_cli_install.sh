#!/usr/bin/env bash
set -euo pipefail
umask 077

pin=8ba63ff1702dc15a7ac47bf68d187ca826f1d9b7
upstream=https://github.com/googlecolab/google-colab-cli.git
root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
tooling="$root/artifacts/colab-tooling"
source="$tooling/source"

mkdir -p "$tooling"
chmod 700 "$tooling"
export UV_CACHE_DIR="$tooling/uv-cache"
export UV_PYTHON_INSTALL_DIR="$tooling/python"
export UV_PROJECT_ENVIRONMENT="$tooling/.venv"
unset VIRTUAL_ENV CONDA_PREFIX

if [[ ! -d "$source/.git" ]]; then
    git clone --no-checkout "$upstream" "$source"
    git -C "$source" -c advice.detachedHead=false checkout --detach "$pin"
fi
if [[ "$(git -C "$source" remote get-url origin)" != "$upstream" ||
      "$(git -C "$source" rev-parse HEAD)" != "$pin" ||
      -n "$(git -C "$source" status --porcelain)" ]]; then
    echo "Expected a clean checkout of the official Colab CLI at $pin in $source" >&2
    exit 1
fi

uv --no-config python install 3.12.12 --no-bin --no-registry
uv --no-config sync --project "$source" --locked --no-default-groups --no-editable \
    --python "$UV_PYTHON_INSTALL_DIR/cpython-3.12.12-linux-$(uname -m)-gnu/bin/python3.12"

# The upstream lock points to a Git build of 0.8.0. The installed CLI wheel
# requires 0.9.0. Keep the other locked dependencies and verify the replacement.
printf '%s\n' 'jupyter-kernel-client==0.9.0 --hash=sha256:77acb8f2f738d97625d6bd01ee8cf21c4d59790b7ba464108712db3870416f20' |
    uv --no-config pip install --python "$UV_PROJECT_ENVIRONMENT/bin/python" \
        --no-deps --only-binary :all: --require-hashes --requirements -
uv --no-config pip check --python "$UV_PROJECT_ENVIRONMENT/bin/python"

# The version callback creates a log even though it needs no credentials.
verify_home="$(mktemp -d /tmp/dg-colab-install.XXXXXXXX)"
trap '"$UV_PROJECT_ENVIRONMENT/bin/python" -c "import shutil, sys; shutil.rmtree(sys.argv[1])" "$verify_home"' EXIT
printf 'Official source commit %s\n' "$pin"
"$UV_PROJECT_ENVIRONMENT/bin/python" -VV
HOME="$verify_home" "$UV_PROJECT_ENVIRONMENT/bin/colab" version
printf 'CLI binary %s\n' "$UV_PROJECT_ENVIRONMENT/bin/colab"
