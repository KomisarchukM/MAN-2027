#!/usr/bin/env python3
"""Report cheap anomaly-detector rates for the labeled dataset."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2

WORKER_DIR = Path(__file__).resolve().parents[1] / "backend" / "worker"
sys.path.insert(0, str(WORKER_DIR))

from scanner import (  # noqa: E402
    _low_contrast_anomaly,
    _micro_text_anomaly,
    _micro_text_extreme_fraction,
)

DEFAULT_DATASET = Path(__file__).resolve().parents[2] / "Create_dataset" / "dataset"
DEFAULT_FOLDERS = (
    "clean",
    "hard_neg_text",
    "micro_text",
    "low_opacity_overlay",
    "low_contrast",
    "near_invisible_contrast",
    "visual_prompt_injection",
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--folders", nargs="*", default=list(DEFAULT_FOLDERS))
    args = parser.parse_args()

    print(
        f"{'folder':24} {'n':>4} {'micro_threat':>13} "
        f"{'micro_indicator':>15} {'low_indicator':>14}"
    )
    for folder in args.folders:
        paths = sorted((args.dataset / folder).glob("*.png"))
        if not paths:
            continue
        micro_threat = 0
        micro_indicator = 0
        low_indicator = 0
        for path in paths:
            image = cv2.imread(str(path))
            if image is None:
                continue
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            micro_threat += _micro_text_extreme_fraction(gray) > 0.02
            micro_indicator += _micro_text_anomaly(gray)[0]
            low_indicator += _low_contrast_anomaly(gray)[0]
        print(
            f"{folder:24} {len(paths):4d} {micro_threat:13d} "
            f"{micro_indicator:15d} {low_indicator:14d}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())