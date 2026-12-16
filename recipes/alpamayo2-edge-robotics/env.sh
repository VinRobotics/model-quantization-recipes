# shellcheck shell=bash
# Paths shared by every script of the recipe. Source it on the host and inside the container.
RECIPE_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
export RECIPE_DIR
export A2ER_WORK=${A2ER_WORK:-$RECIPE_DIR/work}

# Upstream sources (scripts/fetch_sources.sh)
export A2ER_ROBOTICS=$A2ER_WORK/src/alpamayo2-edge-robotics
export A2ER_EDGELLM=$A2ER_WORK/src/alpamayo-recipes/recipes/alpamayo2edge_edgellm

# Checkpoint, sample frames and Python environments
export A2ER_MODEL=${A2ER_MODEL:-$A2ER_WORK/Alpamayo2-Edge-Robotics}
export A2ER_FRAMES=${A2ER_FRAMES:-$A2ER_WORK/frames}
export A2ER_PYTHON=${A2ER_PYTHON:-$A2ER_WORK/env/robotics/bin/python}
export A2ER_HOST_ENV=${A2ER_HOST_ENV:-$A2ER_WORK/env/host}
export A2ER_QUANT_ENV=${A2ER_QUANT_ENV:-$A2ER_WORK/env/quant}

# TensorRT container, and the directory Edge-LLM and its plugin are built in
export A2ER_IMAGE=${A2ER_IMAGE:-nvcr.io/nvidia/tensorrt:26.09-py3}
export A2ER_CONTAINER=${A2ER_CONTAINER:-a2er-trt}
export A2ER_BOARD=${A2ER_BOARD:-$A2ER_WORK/board}
export DOCKER=${DOCKER:-docker}
