import re
import subprocess

import cv2 as cv
import numpy as np


def parse(text: str) -> list[int]:
    values = set()
    for match in re.finditer(
        r"(?<![\w.,])([0-9]{1,5}(?:[.,]\d+)?)\s*(ml|cl|l(?:itre|iter)?s?)\b",
        text.lower(),
    ):
        value = round(
            float(match[1].replace(",", ".")) * {"ml": 1, "cl": 10}.get(match[2], 1000)
        )
        if 20 <= value <= 10000 and not re.search(
            r"(?:lot|batch|rok)\s*[:#-]?\s*$", text[: match.start()], re.IGNORECASE
        ):
            values.add(value)
    return sorted(values)


def read(rgb: np.ndarray) -> list[int]:
    result = subprocess.run(
        ["tesseract", "stdin", "stdout", "--psm", "11"],
        input=cv.imencode(".png", cv.cvtColor(rgb, cv.COLOR_RGB2GRAY))[1].tobytes(),
        capture_output=True,
        timeout=6,
        check=True,
    )
    return parse(result.stdout.decode(errors="ignore"))
