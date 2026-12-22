import argparse
import base64
from pathlib import Path

from .engine import Engine, Options


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("photo", type=Path)
    parser.add_argument("--second", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--no-ocr", action="store_true")
    for key in (
        "nominal_capacity_ml",
        "level",
        "height_mm",
        "marker_mm",
        "full",
        "mode",
        "shape",
    ):
        parser.add_argument(
            "--" + key.replace("_", "-"),
            type=str if key in ("mode", "shape") else float,
        )
    a = vars(parser.parse_args())
    photo, second, out = a.pop("photo"), a.pop("second"), a.pop("out")
    a["ocr"] = not a.pop("no_ocr")
    opt = Options(
        **{k: v for k, v in a.items() if v is not None}, diagnostics=bool(out)
    )
    r = Engine().analyze(
        photo.read_bytes(), second.read_bytes() if second else None, **opt.model_dump()
    )
    if out:
        from .mesh import obj

        out.mkdir(exist_ok=True, parents=True)
        if r.profile:
            (out / "interior.obj").write_text(obj(r.profile))
        for key in ("annotated", "relative_depth"):
            if key in r.diagnostics:
                (out / (key + ".png")).write_bytes(
                    base64.b64decode(r.diagnostics.pop(key))
                )
        for name, data in r.diagnostics.pop("masks", {}).items():
            (out / (name + ".png")).write_bytes(base64.b64decode(data))
        (out / "result.json").write_text(r.model_dump_json(indent=2))
    print(r.model_dump_json(exclude={"profile", "diagnostics"}, indent=2))


if __name__ == "__main__":
    main()
