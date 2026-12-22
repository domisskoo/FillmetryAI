"""Explicit opt-in curation. The service never calls this module automatically."""

from pathlib import Path
from typing import Literal

from pydantic import BaseModel

from bottle_volume.engine import Capacity, Level, Result


class Feedback(BaseModel):
    prediction: Result
    image: str
    bottle_id: str
    group: str
    corrected_level: Level
    confirmed_capacity_ml: Capacity
    remaining_ml: float | None = None
    evidence: Literal["estimated", "measured"]
    reason: str
    consent: bool = False
    approved: bool = False


def export(source: Path, out: Path):
    with out.open("x") as stream:
        for line in source.read_text().splitlines():
            f = Feedback.model_validate_json(line)
            if not f.consent or not f.approved:
                continue
            if (
                f.remaining_ml is not None
                and not 0 <= f.remaining_ml <= f.confirmed_capacity_ml
            ):
                raise ValueError("invalid measured volume")
            import json

            print(
                json.dumps(
                    {
                        "image": f.image,
                        "bottle_id": f.bottle_id,
                        "group": f.group,
                        "level": f.corrected_level,
                        "nominal_capacity_ml": f.confirmed_capacity_ml,
                        "source": f.evidence,
                        "actual_ml": f.remaining_ml
                        if f.evidence == "measured"
                        else None,
                        "reason": f.reason,
                        "version": f.prediction.model_version,
                    }
                ),
                file=stream,
            )
