"""The images' own registration: tile shifts chosen jointly, and view 2's weight from the agreement map
(`trogs26.registration_images`)."""
import cv2
import numpy as np
import pytest

from trogs26 import registration_images as ri
from trogs26.detect import page
from trogs26.registration import Registration


def tile(grid, shifts, scores):
    return {'grid': grid, 'centre': (0.0, 0.0), 'shifts': np.array(shifts, float), 'scores': np.array(scores, float)}


def test_a_peak_is_the_shift_at_which_view_2_sampled_matches_view_1():
    rng = np.random.default_rng(0)
    texture = cv2.GaussianBlur(rng.random((256, 256)).astype(np.float32), (0, 0), 2.0)
    shift = (7.3, -4.6)
    b = cv2.warpAffine(texture, np.float32([[1, 0, shift[0]], [0, 1, shift[1]]]), (256, 256),
                       flags=cv2.INTER_LINEAR)              # b at x + shift holds what texture holds at x
    a = texture[64:192, 64:192].astype(np.float64)
    window = cv2.createHanningWindow((128, 128), cv2.CV_32F).astype(np.float64)
    found = ri._peaks(a, b[64:192, 64:192].astype(np.float64), window, 30.0, 3)
    assert found[0] == pytest.approx(shift, abs=0.3)


def test_a_view_without_paper_has_no_picture(monkeypatch):
    monkeypatch.setattr(ri.relief, 'paper_mask', lambda unit, letter_height: np.zeros(unit.shape, bool))
    with pytest.raises(ValueError, match='no paper'):
        ri.picture(np.full((200, 300), 128, np.uint8), 20., 12.)


def test_a_lone_alias_is_overruled_by_neighbours_that_agree():
    true, alias = (5.0, 0.0), (40.0, 0.0)
    tiles = [tile((r, c), [(0, 0), true], [0.3, 0.6]) for r in range(3) for c in range(3) if (r, c) != (1, 1)]
    tiles.append(tile((1, 1), [(0, 0), true, alias], [0.3, 0.6, 0.65]))   # the alias correlates a little better
    labels = ri.choose(tiles, 10.0)
    assert all(np.allclose(t['shifts'][label], true) for t, label in zip(tiles, labels))


def test_two_regions_that_each_move_together_keep_their_own_shifts_across_the_seam():
    left, right = (12.0, 3.0), (-15.0, 3.0)
    tiles = [tile((r, c), [(0, 0), left, right], [0.2, 0.7, 0.25] if c < 3 else [0.2, 0.25, 0.7])
             for r in range(4) for c in range(6)]
    labels = ri.choose(tiles, 10.0)
    for t, label in zip(tiles, labels):
        assert np.allclose(t['shifts'][label], left if t['grid'][1] < 3 else right)


def test_view_2_weight_follows_the_agreement_and_the_page_image_samples_it_at_its_pixels():
    agreement = {'origin': [50.0, 50.0], 'step': 100.0, 'tile': 200.0,
                 'correlation': [[0.9, 0.1, None], [0.25, 0.9, 0.9]]}
    weights = ri.view2_weight(agreement, [[50, 50], [150, 50], [250, 50], [50, 150], [100, 50], [-500, 900]])
    assert weights == pytest.approx([1.0, 0.0, 1.0, 0.5, 0.5, 0.5])   # unmeasured: 1; beyond the grid: held
    source, size = (300, 200), (150, 100)
    image = ri.view2_weight_image(agreement, size, source)
    pixels = np.array([[x, y] for y in range(0, 100, 7) for x in range(0, 150, 11)], float)
    frame = page.ScaleFrame(source, size)
    # OpenCV interpolates at 1/32 of a grid step, and the weight changes by at most 1 per step here
    assert image[pixels[:, 1].astype(int), pixels[:, 0].astype(int)] == pytest.approx(
        ri.view2_weight(agreement, frame.inverse(pixels)), abs=0.02)


def test_a_packed_page_is_mono_where_view_2_has_no_weight():
    rng = np.random.default_rng(1)
    gray1, gray2 = (rng.integers(0, 255, (120, 160), dtype=np.uint8) for _ in range(2))
    frame = page.ScaleFrame((160, 120), (160, 120))
    identity = Registration('similarity', {'matrix': [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]})
    weight = np.ones((120, 160), np.float32)
    weight[:, :80] = 0
    packed = page.make_page(gray1, gray2, identity, frame, packed=True, view2_weight=weight)
    plain = page.make_page(gray1, gray2, identity, frame, packed=True)
    assert np.array_equal(packed[:, :80, 1], packed[:, :80, 0]) and np.array_equal(packed[:, :80, 2], packed[:, :80, 0])
    assert np.array_equal(packed[:, 80:], plain[:, 80:])
