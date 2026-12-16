#!/usr/bin/env bash
# Start the TensorRT 11.3 container (JetPack 7.1 ships TensorRT 10.13) and prepare its Edge-LLM build environment.
# Paths are the same inside and outside, so the recipe must stay where it was when the container was created.
set -euo pipefail
# shellcheck source=../env.sh
source "$(dirname "${BASH_SOURCE[0]}")/../env.sh"
command -v uv >/dev/null || { echo "uv is required" >&2; exit 1; }

mounts=(-v "$RECIPE_DIR:$RECIPE_DIR")
# The image has no tegrastats; bench/ samples the module power with it
[[ -x /usr/bin/tegrastats ]] && mounts+=(-v /usr/bin/tegrastats:/usr/bin/tegrastats:ro)
for dir in "$A2ER_WORK" "$(realpath "$A2ER_MODEL")" "$(realpath "$A2ER_FRAMES")"; do
    [[ $dir == "$RECIPE_DIR"/* ]] || mounts+=(-v "$dir:$dir")
done
mkdir -p "$A2ER_BOARD"/{bin,cache/tmp}
cp "$(command -v uv)" "$A2ER_BOARD/bin/uv"

# shellcheck disable=SC2086  # A2ER_DOCKER_ARGS holds several arguments
$DOCKER run -d --name "$A2ER_CONTAINER" --runtime nvidia --gpus all --ipc host --network host \
    "${mounts[@]}" ${A2ER_DOCKER_ARGS:-} "$A2ER_IMAGE" sleep infinity
$DOCKER exec -i -e B="$A2ER_BOARD" -e E="$A2ER_EDGELLM" "$A2ER_CONTAINER" bash -se <<'EOT'
set -euo pipefail
# The layout of the TensorRT SDK that the NVIDIA recipe expects
mkdir -p /opt/trtroot
ln -sfn /usr/include/aarch64-linux-gnu /opt/trtroot/include
ln -sfn /usr/lib/aarch64-linux-gnu /opt/trtroot/lib
ln -sfn /opt/tensorrt/bin /opt/trtroot/bin
# Only the container's TensorRT, not the rest of its site-packages, for the robotics environment
mkdir -p /opt/trtpy
ln -sfn /usr/local/lib/python3.12/dist-packages/tensorrt /opt/trtpy/tensorrt
cd "$B"
[ -x venv/bin/python ] || bin/uv venv -q --system-site-packages --python /usr/bin/python3.12 venv
UV_CACHE_DIR=$B/cache/uv UV_PROJECT_ENVIRONMENT=$B/venv bin/uv sync --project "$E" --frozen --inexact \
    --no-install-project --no-install-package alpamayo-recipes --quiet
EOT
echo "container $A2ER_CONTAINER is ready"
