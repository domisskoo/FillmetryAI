#!/usr/bin/env bash
# Explicit opt-in developer download. Never invoked by production.
set -euo pipefail
mkdir -p models/sam
cd models/sam
repo=https://github.com/sagieppel/Segment_Anything2_Trained_for_Semantic_Seg_Vessell_Fill_level.git
rev=4876f479e027ec3f304aaeb7ca86a653ae2186a3
if [[ ! -d upstream/.git ]]; then git init -q upstream; fi
git -C upstream fetch --depth 1 "$repo" "$rev"
git -C upstream checkout --detach "$rev" --quiet
# Use Python sources, excluding upstream precompiled binaries.
mkdir -p runtime/sam2_configs
git -C upstream archive "$rev" -- 'sam2/*.py' 'sam2_configs/sam2_hiera_s.yaml' LICENSE | tar -x -C runtime
touch runtime/sam2_configs/__init__.py
if [[ ! -e model_small.torch ]]; then
    curl -fsSL 'https://drive.usercontent.google.com/download?id=1xY-42gDw9qG122IUvsy7BA-NkyGQm0YM&export=download&confirm=t' -o model_small.download
    echo 'dcd97bdc724a8bba9b73d25ce0bb287790f7a334b05af7e28b3e3901e26b45e9  model_small.download' | sha256sum -c
    mv model_small.download model_small.torch
fi
echo 'dcd97bdc724a8bba9b73d25ce0bb287790f7a334b05af7e28b3e3901e26b45e9  model_small.torch' | sha256sum -c
