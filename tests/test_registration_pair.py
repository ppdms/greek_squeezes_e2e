"""`register_pair` on a synthetic pair: view 2 is view 1 warped by a known similarity, the letter centres follow."""
from __future__ import annotations

import cv2
import numpy as np
import pytest

from trogs26.registration import register_pair

HEIGHT, WIDTH = 480, 640


def synthetic_pair():
    rng = np.random.default_rng(0)
    texture = cv2.GaussianBlur(rng.random((HEIGHT, WIDTH)).astype(np.float32), (0, 0), 5)
    gray1 = np.uint8(255 * (texture - texture.min()) / (texture.max() - texture.min()))
    angle, shift = np.deg2rad(4.), np.array([25., -18.])
    # The map Rotation2 -> Rotation1: p1 = A p2 + shift. View 2 shows view 1 through its inverse.
    matrix = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    gray2 = cv2.warpAffine(gray1, np.column_stack([matrix, shift]), (WIDTH, HEIGHT),
                           flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
    centres1 = rng.uniform([150., 120.], [490., 360.], (80, 2))
    centres2 = (centres1 - shift) @ matrix  # p2 = A^-1 (p1 - shift)
    return gray1, gray2, centres1, centres2


def test_the_map_carries_view_2_centres_onto_view_1_centres():
    gray1, gray2, centres1, centres2 = synthetic_pair()
    registration = register_pair(gray1, gray2, centres1, centres2, letter_height=20.)
    assert registration.apply(centres2) == pytest.approx(centres1, abs=1.)
    assert registration.quality == 'pass' and registration.inlier_fraction >= .98
