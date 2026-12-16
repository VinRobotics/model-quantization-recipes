#!/usr/bin/env bash
# Clone the NVIDIA sources at the tested commits, apply the patches, and fetch the checkpoint and the sample frames.
set -euo pipefail
# shellcheck source=../env.sh
source "$(dirname "${BASH_SOURCE[0]}")/../env.sh"

RECIPES_COMMIT=f8528d43ed1433b9a4d09d547facfe371f1ed527
ROBOTICS_COMMIT=43ad0a2734b3ffdf848ef3bb41ceb26019d3aaf8
MODEL_REVISION=633166207f038c0f2f986b98bb2237e081f07c0d
FRAMES_COMMIT=7a5c62400ac45b313d9b709c740b64191556a242
FRAMES_SHA256=a45e6701d43ccd96932189296726096726cc3aebeb2ad5f44157ff7d1d518d70

clone() { # url commit directory patch
    if [[ -d $3 ]]; then
        echo "$3 exists, skipped"
        return
    fi
    git init -q "$3.tmp"
    git -C "$3.tmp" remote add origin "$1"
    git -C "$3.tmp" fetch -q --depth 1 origin "$2"
    git -C "$3.tmp" checkout -q FETCH_HEAD
    git -C "$3.tmp" apply "$RECIPE_DIR/patches/$4"
    mv "$3.tmp" "$3"
}

mkdir -p "$A2ER_WORK/src" "$A2ER_FRAMES"
clone https://github.com/NVlabs/alpamayo-recipes.git "$RECIPES_COMMIT" \
    "$A2ER_WORK/src/alpamayo-recipes" alpamayo-recipes.patch
clone https://github.com/NVlabs/alpamayo2-edge-robotics.git "$ROBOTICS_COMMIT" \
    "$A2ER_WORK/src/alpamayo2-edge-robotics" alpamayo2-edge-robotics.patch
# TensorRT Edge-LLM v0.11.1
git -C "$A2ER_WORK/src/alpamayo-recipes" submodule update --init --recursive --depth 1 \
    recipes/alpamayo2edge_edgellm/tensorrt-edge-llm

if [[ ! -d $A2ER_FRAMES/realworld_sample_data1 ]]; then
    archive=$A2ER_WORK/realworld_sample_data.tar.gz
    curl -fL --retry 3 -o "$archive" \
        "https://raw.githubusercontent.com/InternRobotics/InternNav/$FRAMES_COMMIT/assets/realworld_sample_data.tar.gz"
    echo "$FRAMES_SHA256  $archive" | sha256sum -c -
    tar xzf "$archive" -C "$A2ER_FRAMES"
fi

if [[ ! -f $A2ER_MODEL/config.json ]]; then
    hf download nvidia/Alpamayo2-Edge-Robotics --revision "$MODEL_REVISION" --local-dir "$A2ER_MODEL"
fi
