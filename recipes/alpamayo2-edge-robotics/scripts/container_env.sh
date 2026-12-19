# shellcheck shell=bash
# Source inside the container to run the policy: robotics environment, TensorRT 11.3 and the Edge-LLM plugin.
# shellcheck source=../env.sh
source "$(dirname "${BASH_SOURCE[0]}")/../env.sh"
export PATH=${A2ER_PYTHON%/*}:/usr/local/cuda/bin:$PATH
export PYTHONPATH=/opt/trtpy:$A2ER_ROBOTICS/src:$RECIPE_DIR/runtime
export LD_LIBRARY_PATH=/opt/trtroot/lib
export EDGELLM_PLUGIN_PATH=$A2ER_BOARD/edgellm/build/libNvInfer_edgellm_plugin.so
