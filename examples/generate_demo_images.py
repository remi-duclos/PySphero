"""Generate 3 synthetic optical microscopy images for single-image and batch testing."""

from __future__ import annotations

from pathlib import Path

import cv2 as cv
import numpy as np
from PIL import Image


def generate_demo_set(out_dir: Path) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(123)
    created: list[Path] = []

    for idx in range(1, 4):
        h, w = 650, 900
        # Brightfield background with realistic optical vignetting
        yy, xx = np.mgrid[0:h, 0:w]
        dist = np.sqrt(((xx - w / 2) / w) ** 2 + ((yy - h / 2) / h) ** 2)
        bg = np.clip(235.0 - 55.0 * dist, 150, 240).astype(np.uint8)
        noise = rng.normal(0, 2.5, size=(h, w))
        gray = np.clip(bg.astype(np.float32) + noise, 0, 255).astype(np.uint8)
        img = np.stack([gray, gray, gray], axis=-1)

        # Generate ~35 spheres from a realistic bimodal size distribution
        placed: list[tuple[int, int, int]] = []
        for _ in range(90):
            r = int(rng.choice([rng.normal(14, 2.5), rng.normal(28, 3.5)], p=[0.7, 0.3]))
            r = int(np.clip(r, 7, 42))
            x = int(rng.integers(5, w - 5))
            y = int(rng.integers(5, h - 55))  # leave space for bottom scale bar banner
            if all((x - px) ** 2 + (y - py) ** 2 > (r + pr + 3) ** 2 for px, py, pr in placed):
                placed.append((x, y, r))
                shade = int(rng.integers(45, 75))
                cv.circle(img, (x, y), r, (shade, shade, shade), -1, cv.LINE_AA)
                # Subtle bright center reflection typical of optical microscopy
                cv.circle(
                    img, (x - r // 4, y - r // 4), max(2, r // 4), (165, 165, 165), -1, cv.LINE_AA
                )
            if len(placed) >= 35:
                break

        # Bottom microscope banner with 100 um scale bar (= 144 px at 694.17 nm/px)
        img[h - 45 :, :] = (30, 30, 30)
        cv.line(img, (40, h - 22), (184, h - 22), (255, 255, 255), 3)
        cv.putText(
            img,
            "100 um (694.17 nm/px) - Demo OM",
            (200, h - 16),
            cv.FONT_HERSHEY_SIMPLEX,
            0.55,
            (235, 235, 235),
            1,
            cv.LINE_AA,
        )

        out_path = out_dir / f"demo_OM_0{idx}.png"
        Image.fromarray(img).save(out_path)
        created.append(out_path)

    return created


if __name__ == "__main__":
    paths = generate_demo_set(Path(__file__).parent)
    for p in paths:
        print(f"Created: {p}")
