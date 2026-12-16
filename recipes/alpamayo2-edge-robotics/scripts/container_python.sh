#!/usr/bin/env bash
# A Python interpreter that runs inside the TensorRT container, for callers that expect a path to python
# (VLNCE_SERVER_PYTHON). `docker exec` does not forward signals, so the process is stopped by its --port argument:
# every server needs its own port.
# shellcheck source=../env.sh
source "$(dirname "${BASH_SOURCE[0]}")/../env.sh"
env_args=()
while IFS= read -r entry; do
    env_args+=(-e "$entry")
done < <(env | grep -E '^(A2ER_|VLNCE_|CUDA_VISIBLE|PYTORCH_|OMP_NUM|HF_HUB_OFFLINE|TRANSFORMERS_OFFLINE|PYTHONUNBUFFERED|PYTHONDONTWRITEBYTECODE)')

port=""
previous=""
for arg in "$@"; do
    [[ $previous == --port ]] && port=$arg
    previous=$arg
done
kill_server() {
    [[ -n $port ]] && $DOCKER exec "$A2ER_CONTAINER" pkill -TERM -f -- "--port $port" 2>/dev/null
}
# shellcheck disable=SC2329  # called by the trap
stop() {
    kill_server
    wait "$child" 2>/dev/null
    exit 143
}
trap stop TERM INT HUP

# shellcheck disable=SC2016
$DOCKER exec -i -w "$PWD" "${env_args[@]}" -e CALLER_PYTHONPATH="${PYTHONPATH:-}" \
    -e CONTAINER_ENV="$RECIPE_DIR/scripts/container_env.sh" "$A2ER_CONTAINER" \
    bash -c 'source "$CONTAINER_ENV"; export PYTHONPATH=$PYTHONPATH:$CALLER_PYTHONPATH; exec python "$@"' _ "$@" &
child=$!
wait "$child"
status=$?
kill_server
exit $status
