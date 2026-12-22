#!/usr/bin/env bash
# Official public sample files only. Do not mix the example labels with measured ml.
set -euo pipefail
root=${1:-data/example-imports}
repo=sagieppel/Predicting-3D-shape-of-liquid-and-objects-inside-transparent-vessels-as-XYZ-map-from-a-single-image
rev=70746b7b96c511cfa405e285dc5539f98e94df78
for f in LabPics/34Train/{Image.jpg,SemanticMaps/FullImage/{Vessel,Liquid,Transparent}.png} TranProteus/2647/{VesselWithContent_Frame_0_RGB.jpg,VesselMask.png,Content_Frame_0_Mask.png,VesselWithContent_Frame_0_Depth.png}; do
  mkdir -p "$root/raw/$(dirname "$f")"
  curl -fsSL "https://raw.githubusercontent.com/$repo/$rev/Example/Train/$f" -o "$root/raw/$f"
done
python -m training.dataset "$root/raw" "$root" > "$root/lab.jsonl"
python -m training.transproteus "$root/raw" "$root" > "$root/trans.jsonl"
python - "$root" <<'PY'
from pathlib import Path
import numpy as np
from training.dataset import load
import sys
root=Path(sys.argv[1])
for ds,pixels in [("lab",113012),("trans",104144)]:
    rows=load(root/(ds+".jsonl"))
    assert len(rows)==1 and rows[0]["split"]=="train"
    with np.load(root/rows[0]["annotation"]) as f:
        assert f["masks"][0].sum()==pixels
        if ds=="lab":assert f["masks"][1].sum()==24410
        else:assert f["raw_depth"].any()
    print(ds,pixels)
PY
