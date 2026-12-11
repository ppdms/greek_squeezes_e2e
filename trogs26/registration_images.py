"""A registration of the two views from the images alone, which replaces the detector record's map before the relief is
fused.

    python -m trogs26.registration_images --group oof|new [--splits trogs26] [--jobs 4] [--config F]

The detector registers view 2 onto view 1 on the letter centres it finds in both (`trogs26.registration`); a worn
page gives the two views different detections. The images hold a better signal. Each view is lit along one image
axis and shows the height's derivative along it; its derivative across the light is then the mixed derivative h_xy
(`trogs26.relief`), which does not depend on the lighting. So the size of each view's own across-light derivative
is the same picture of the squeeze in both views, and they can be registered like two photographs of one thing:

    coarse   phase correlation of the two pictures over quarter turns +-5 degrees (letters 12 px high)
    fine     ECC, Euclidean then affine (letters 24 px high)
    local    three times, coarse to fine (`LEVELS`: tiles of 12, 6 and 6 letter heights, shifts up to 5, 1.5 and
             0.5): over half-overlapping tiles, the shift of every tile chosen jointly with its neighbours' (below),
             the shifts of the tiles that then correlate at least `ACCEPT` fitted by a thin-plate spline on the
             affine map (the model of `trogs26.registration`, `registration._tps_parameters`), smoothed until it
             keeps its orientation. The first level reaches the parts of a stitched scan that the affine map leaves
             letters apart.

Text is nearly periodic, so a tile's strongest phase-correlation peak can be a shift by a letter or a line, and on
large tiles the chance of such a peak depends on where the tile grid falls. Each tile therefore offers several shifts:
staying where it is and its `PEAKS` strongest peaks within reach, each with the correlation of the pictures it gives.
The shifts are chosen together, by min-sum belief propagation over the tile grid (4-neighbours), minimising the
tiles' negative correlations plus `SMOOTH` per letter height of difference between neighbouring shifts, counted up to
`TRUNCATE` letter heights: a lone shift that its neighbours do not share must pay for itself in correlation, while a
region that moves together (a part of a stitched scan) pays only along its border. No setting depends on the page.

Both views are scaled by the letter height of view 1's first detection pass. The only other thing taken from the
detector is the record's own map (`fitted`), which the last two local levels also refine (`refined`). Each of the
three candidates is measured on the images alone, by the tiles' median correlation of the pictures once it carries
view 2 onto view 1, and the best one is `chosen`. A candidate that cannot carry view 2 (a piecewise map whose inverse
does not converge somewhere on view 1's frame) is measured as its error and is not chosen.

The chosen map's agreement map (`agreement_map`) keeps, over the tiles of the measure, how well the pictures
correlate through it; `view2_weight` turns it into view 2's weight at any point of view 1, rising from 0 to 1 as the
correlation crosses `ACCEPT` to `AGREE` (1 where no tile was measured). `trogs26.detect.redetect` reads view 2 only
as far as that weight lets it, as the relief fades view 2 out where the views disagree (`trogs26.relief`).

The stage rewrites every chain's records of the pages of its group (`chains/f{k}/{group}/det/{base}.json`; group 'new':
the pages of `--splits`, group 'oof': the squeezes of fold k): the chosen map replaces `model` and `parameters` of
`registration`, whose inlier fraction, quality and diagnostics stay, and `registration.diagnostics.images` keeps the
choice, the candidates' measures, the map replaced and the chosen map's agreement map (`agreement`). A record that
holds `images` already is left alone. The relit crop caches are keyed on the record's bytes, so the next crop stage
cuts them again
(`python -m trogs26.dino.stage crops --input relit --group oof|new [--splits trogs26]`).
Before that, `python -m trogs26.detect.redetect` detects again the pages whose reading the chosen map changes.

Inputs: the chains' detector records, the images of the pages.
"""
from __future__ import annotations

import argparse
import json
import math
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from . import config, data, relief
from .layout import Work
from .registration import (Registration, _apply, _homogeneous, _minimum_jacobian, _scale_frame, _source_probes,
                           _tps_parameters)

COARSE_PX, FINE_PX, LOCAL_PX = 12.0, 24.0, 32.0   # letter height at each stage, pixels
PICTURE_LH = 0.08          # smoothing of the across-light derivative's size, letter heights
LEVELS = ((12.0, 5.0), (6.0, 1.5), (6.0, 0.5))   # local stages: (tile side, largest shift), letter heights
TILE_LH = 6.0              # tiles of the agreement
ACCEPT = 0.2               # a tile's shift counts if its pictures then correlate at least this much
AGREE = 0.3
REGULARISATIONS = (4., 16., 64., 256., 1024.)
PEAKS = 4                  # phase-correlation peaks a tile offers besides staying where it is
SMOOTH = 0.15              # cost of a difference between neighbouring tiles' shifts, per letter height ...
TRUNCATE = 1.5             # ... counted up to this many letter heights (a seam costs at most SMOOTH * TRUNCATE)
ROUNDS = 30                # rounds of belief propagation


def picture(gray: np.ndarray, letter_height: float, letter_px: float) -> tuple[np.ndarray, np.ndarray, float]:
    """(the size of the view's across-light derivative, its paper mask, the scale) with letters `letter_px` high:
    0 off the paper, divided by its root mean square on it. A view with no paper to measure on raises ValueError."""
    scale = min(1.0, letter_px / letter_height)
    small = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if scale < 1 else gray
    lh = letter_height * scale
    unit = small.astype(np.float32) / 255.0
    mask = relief.paper_mask(unit, lh)
    shade = relief.flatten(unit, mask, relief.FLATTEN_LH * lh)
    sigma = max(relief.MIXED_LH * lh, 0.6)
    dx, dy = relief._derivative(shade, sigma, 1, 0), relief._derivative(shade, sigma, 0, 1)
    inside = mask & (cv2.erode(mask.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0)
    if not inside.any():
        raise ValueError('no paper in the view: nothing to register it on')
    across = dy if np.mean(dx[inside] ** 2) > np.mean(dy[inside] ** 2) else dx   # lit along x: its y derivative
    size = cv2.GaussianBlur(np.abs(across), (0, 0), max(PICTURE_LH * lh, 0.8))
    size = np.where(inside, size, 0.0).astype(np.float32)
    return size / max(float(np.sqrt(np.mean(size[inside] ** 2))), 1e-9), mask, scale


def to_original(matrix: np.ndarray, scale: float) -> np.ndarray:
    """A 2x3 map between pictures at `scale` as a map between original pixels."""
    return (np.linalg.inv(_scale_frame(scale)) @ _homogeneous(matrix) @ _scale_frame(scale))[:2]


def to_scale(matrix: np.ndarray, scale: float) -> np.ndarray:
    return (_scale_frame(scale) @ _homogeneous(matrix) @ np.linalg.inv(_scale_frame(scale)))[:2]


def coarse(a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, float]:
    """(2x3 map of picture `a` onto picture `b`, the phase correlation's peak): the best quarter turn +-5 degrees
    and shift, as `registration._fit_images` searches them."""
    side = cv2.getOptimalDFTSize(math.ceil(max(*a.shape, *b.shape) * math.sqrt(2)))
    target = np.zeros((side, side), np.float32)
    target[:b.shape[0], :b.shape[1]] = b
    window = cv2.createHanningWindow((side, side), cv2.CV_32F)
    best = None
    for quarter in (0, 90, 180, 270):
        for offset in np.arange(-5., 5.01, .5):
            matrix = cv2.getRotationMatrix2D((a.shape[1] / 2, a.shape[0] / 2), quarter + offset, 1.)
            matrix[:, 2] += [(b.shape[1] - a.shape[1]) / 2, (b.shape[0] - a.shape[0]) / 2]
            moving = cv2.warpAffine(a, matrix, (side, side))
            shift, peak = cv2.phaseCorrelate(moving, target.copy(), window)
            if best is None or peak > best[0]:
                matrix[:, 2] += shift
                best = (peak, matrix)
    return best[1], float(best[0])


def fine(a: np.ndarray, b: np.ndarray, matrix: np.ndarray) -> tuple[np.ndarray, list]:
    """`matrix` (picture `a` onto `b`, both at the fine scale) corrected by ECC, Euclidean then affine."""
    size = (b.shape[1], b.shape[0])
    aligned = cv2.warpAffine(a, matrix, size)
    valid = cv2.erode(cv2.warpAffine(np.ones(a.shape, np.uint8), matrix, size), np.ones((7, 7), np.uint8))
    correction = np.eye(3, dtype=np.float32)[:2]
    scores = []
    for motion in (cv2.MOTION_EUCLIDEAN, cv2.MOTION_AFFINE):
        previous = correction.copy()
        try:
            score, correction = cv2.findTransformECC(b, aligned, correction, motion,
                                                     (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 80, 1e-5),
                                                     inputMask=valid, gaussFiltSize=5)
            scores.append(float(score))
        except cv2.error:
            correction = previous
    return (np.linalg.inv(_homogeneous(correction)) @ _homogeneous(matrix))[:2], scores


def source_maps(registration: Registration, shape: tuple[int, int], scale: float) -> tuple[np.ndarray, np.ndarray]:
    """For every pixel of view 1's frame at `scale`, where `registration` (original pixels) finds it in view 2's frame
    at `scale`: the (x, y) maps `cv2.remap` takes."""
    h, w = shape
    step = 16
    gy, gx = np.mgrid[0:h + step:step, 0:w + step:step].astype(np.float64)
    original1 = np.stack([(gx.ravel() + .5) / scale - .5, (gy.ravel() + .5) / scale - .5], axis=1)
    original2 = registration.inverse().apply(original1)
    coarse_x = (scale * (original2[:, 0] + .5) - .5).reshape(gx.shape).astype(np.float32)
    coarse_y = (scale * (original2[:, 1] + .5) - .5).reshape(gy.shape).astype(np.float32)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32) / step
    map_x = cv2.remap(coarse_x, xx, yy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    map_y = cv2.remap(coarse_y, xx, yy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    return map_x, map_y


def warp(image: np.ndarray, registration: Registration, shape: tuple[int, int], scale: float) -> np.ndarray:
    """A view-2 picture at `scale` carried onto view 1's frame at the same scale by `registration` (original
    pixels), as `relief.second_view_on_first` resamples."""
    map_x, map_y = source_maps(registration, shape, scale)
    return cv2.remap(image, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)


def _ncc(a: np.ndarray, b: np.ndarray) -> float:
    x, y = a.astype(np.float64).ravel(), b.astype(np.float64).ravel()
    x, y = x - x.mean(), y - y.mean()
    return float((x * y).sum() / max(math.sqrt((x * x).sum() * (y * y).sum()), 1e-20))


def _tile_side(shape: tuple[int, int], lh: float, tile_lh: float) -> int:
    return max(2, min(max(32, int(tile_lh * lh)), *shape)) // 2 * 2


def _tiles(one: np.ndarray, mask: np.ndarray, tile: int):
    """(row, column, y0, x0) of the half-overlapping tiles of side `tile` that lie on the paper (`mask`)."""
    for row, y0 in enumerate(range(0, one.shape[0] - tile + 1, tile // 2)):
        for column, x0 in enumerate(range(0, one.shape[1] - tile + 1, tile // 2)):
            if mask[y0:y0 + tile, x0:x0 + tile].mean() >= 0.6:
                yield row, column, y0, x0


def _peaks(a: np.ndarray, b: np.ndarray, window: np.ndarray, reach: float, count: int) -> list[tuple[float, float]]:
    """Up to `count` shifts (x, y), at most `reach` long, at which `b` sampled at x + shift matches `a` at x: the
    highest local maxima (5x5) of the phase correlation, each refined by a parabola through its neighbours."""
    spectrum = np.conj(np.fft.fft2(a * window)) * np.fft.fft2(b * window)
    spectrum /= np.abs(spectrum) + 1e-9
    surface = np.fft.fftshift(np.real(np.fft.ifft2(spectrum))).astype(np.float32)
    h, w = surface.shape
    ys, xs = np.nonzero(surface >= cv2.dilate(surface, np.ones((5, 5), np.uint8)))
    inside = np.hypot(xs - w // 2, ys - h // 2) <= reach
    ys, xs = ys[inside], xs[inside]
    best = np.argsort(-surface[ys, xs])[:count]
    found = []
    for y, x in zip(ys[best], xs[best]):
        offset = [0.0, 0.0]
        if 0 < y < h - 1 and 0 < x < w - 1:
            for axis, (low, high) in enumerate(((surface[y, x - 1], surface[y, x + 1]),
                                                (surface[y - 1, x], surface[y + 1, x]))):
                curvature = low - 2 * surface[y, x] + high
                if curvature < 0:
                    offset[axis] = float(np.clip(0.5 * (low - high) / curvature, -.5, .5))
        found.append((float(x - w // 2 + offset[0]), float(y - h // 2 + offset[1])))
    return found


def _shifted_correlation(a: np.ndarray, b: np.ndarray, dx: float, dy: float) -> float | None:
    """The correlation of `a` with `b` sampled at x + (dx, dy), inside the margin the shift needs (None if the
    margin leaves nothing of the tile)."""
    tile = a.shape[0]
    margin = int(math.ceil(max(abs(dx), abs(dy)))) + 1
    if 2 * margin >= tile:
        return None
    moved = cv2.warpAffine(b, np.float32([[1, 0, dx], [0, 1, dy]]), (tile, tile),
                           flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
    return _ncc(a[margin:-margin, margin:-margin], moved[margin:-margin, margin:-margin])


def tile_candidates(one: np.ndarray, two: np.ndarray, mask: np.ndarray, lh: float, tile_lh: float,
                    reach_lh: float) -> list[dict]:
    """The half-overlapping tiles of `tile_lh` letter heights on the paper (`mask`) and the shifts each offers (module
    docstring): `grid` (row, column), `centre` (x, y), `shifts` (k, 2), staying where it is first, with `two` sampled
    at x + shift matching `one`, and `scores` (k,), the pictures' correlation under each."""
    tile = _tile_side(one.shape, lh, tile_lh)
    window = cv2.createHanningWindow((tile, tile), cv2.CV_32F).astype(np.float64)
    tiles = []
    for row, column, y0, x0 in _tiles(one, mask, tile):
        a = np.ascontiguousarray(one[y0:y0 + tile, x0:x0 + tile])
        b = np.ascontiguousarray(two[y0:y0 + tile, x0:x0 + tile])
        shifts, scores = [(0.0, 0.0)], [_shifted_correlation(a, b, 0.0, 0.0)]
        for dx, dy in _peaks(a.astype(np.float64), b.astype(np.float64), window, reach_lh * lh, PEAKS):
            score = _shifted_correlation(a, b, dx, dy) if math.hypot(dx, dy) >= 0.5 else None   # else: staying
            if score is not None:
                shifts.append((dx, dy))
                scores.append(score)
        tiles.append({'grid': (row, column), 'centre': (x0 + tile / 2, y0 + tile / 2), 'shifts': np.array(shifts),
                      'scores': np.array(scores)})
    return tiles


def choose(tiles: list[dict], lh: float) -> list[int]:
    """Each tile's shift (an index into its `shifts`), chosen jointly (module docstring): min-sum belief propagation
    over the 4-neighbourhood of the tile grid, `ROUNDS` rounds, unary cost the negative correlation, pairwise cost
    `SMOOTH` * min(|difference of the shifts| / `lh`, `TRUNCATE`)."""
    where = {tile['grid']: index for index, tile in enumerate(tiles)}
    neighbours = [[where[(tile['grid'][0] + dy, tile['grid'][1] + dx)] for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1))
                   if (tile['grid'][0] + dy, tile['grid'][1] + dx) in where] for tile in tiles]
    unary = [-tile['scores'] for tile in tiles]
    pairwise = {(i, j): SMOOTH * np.minimum(np.linalg.norm(tiles[i]['shifts'][:, None] - tiles[j]['shifts'][None],
                                                           axis=2) / lh, TRUNCATE)
                for i, near in enumerate(neighbours) for j in near}
    messages = {edge: np.zeros(len(tiles[edge[1]]['scores'])) for edge in pairwise}
    for _ in range(ROUNDS):
        updated = {}
        for i, j in messages:
            incoming = unary[i] + sum(messages[k, i] for k in neighbours[i] if k != j)
            message = (incoming[:, None] + pairwise[i, j]).min(axis=0)
            updated[i, j] = message - message.min()
        messages = updated
    return [int(np.argmin(unary[i] + sum(messages[k, i] for k in neighbours[i]))) for i in range(len(tiles))]


def tile_correlations(one: np.ndarray, two: np.ndarray, mask: np.ndarray, lh: float, tile_lh: float
                      ) -> tuple[int, list[tuple[int, int, float]]]:
    """(tile side, (row, column, correlation) of every half-overlapping tile of `tile_lh` letter heights on the
    paper), the pictures as they are."""
    tile = _tile_side(one.shape, lh, tile_lh)
    return tile, [(row, column, _ncc(one[y0:y0 + tile, x0:x0 + tile], two[y0:y0 + tile, x0:x0 + tile]))
                  for row, column, y0, x0 in _tiles(one, mask, tile)]


def local(registration: Registration, one: np.ndarray, picture2: np.ndarray, mask1: np.ndarray, scale: float,
          letter_height: float, source_size, tile_lh: float, reach_lh: float) -> tuple[Registration, dict]:
    """`registration` with a thin-plate spline through the tiles' jointly chosen shifts (module docstring), and what
    was found: the tiles, those whose chosen shift correlates at least `ACCEPT` (`constraints`), those that move
    (`shifted`) and those whose choice is not their own best (`overruled`)."""
    lh = letter_height * scale
    two = warp(picture2, registration, one.shape, scale)
    tiles = tile_candidates(one, two, mask1 & (two > 0), lh, tile_lh, reach_lh)
    labels = choose(tiles, lh)
    kept = [(tile['centre'], tile['shifts'][label]) for tile, label in zip(tiles, labels)
            if tile['scores'][label] >= ACCEPT]
    centres = np.array([centre for centre, _ in kept], np.float64).reshape(-1, 2)
    shifts = np.array([shift for _, shift in kept], np.float64).reshape(-1, 2)
    found = {'tiles': len(tiles), 'constraints': len(kept), 'shifted': sum(label != 0 for label in labels),
             'overruled': sum(label != int(np.argmax(tile['scores'])) for tile, label in zip(tiles, labels)),
             'median_shift_lh': float(np.median(np.hypot(*shifts.T)) / lh) if len(shifts) else 0.0}
    if len(kept) < 6:
        return registration, found
    # the content now at x + shift belongs at x: the view-2 point that lands on x + shift must land on x
    target = (centres + .5) / scale - .5
    source = registration.inverse().apply((centres + shifts + .5) / scale - .5)
    matrix = np.asarray(registration.parameters['matrix'])
    probes = _source_probes(source, letter_height, source_size)
    for regularisation in REGULARISATIONS:
        tps = _tps_parameters(source, target - _apply(matrix, source), letter_height, regularisation)
        candidate = Registration('piecewise', {'matrix': matrix.tolist(), 'tps': tps})
        if _minimum_jacobian(candidate, probes) > 0:
            return candidate, {**found, 'regularisation': regularisation}
    return registration, found


def measure(registration: Registration, one: np.ndarray, two: np.ndarray, mask1: np.ndarray, scale: float,
            letter_height: float) -> dict:
    """How well view 2's picture carried by `registration` matches view 1's, over the tiles of the paper."""
    moved = warp(two, registration, one.shape, scale)
    still = np.array([c for _, _, c in tile_correlations(one, moved, mask1 & (moved > 0), letter_height * scale,
                                                         TILE_LH)[1]])
    return {'agreement': float(np.mean(still >= AGREE)) if len(still) else 0.0,
            'median_correlation': float(np.median(still)) if len(still) else 0.0}


def agreement_map(registration: Registration, one: np.ndarray, two: np.ndarray, mask1: np.ndarray, scale: float,
                  letter_height: float) -> dict:
    """The correlation of the pictures through `registration` on each tile of `measure`, as a grid over view 1's
    original pixels: tile centres at `origin` + `step` * (column, row), `correlation[row][column]` (None where no
    tile was measured), the tile side `tile` (all in original pixels)."""
    moved = warp(two, registration, one.shape, scale)
    tile, tiles = tile_correlations(one, moved, mask1 & (moved > 0), letter_height * scale, TILE_LH)
    rows = len(range(0, one.shape[0] - tile + 1, tile // 2))
    columns = len(range(0, one.shape[1] - tile + 1, tile // 2))
    grid = [[None] * columns for _ in range(rows)]
    for row, column, correlation in tiles:
        grid[row][column] = correlation
    return {'origin': [(tile / 2 + .5) / scale - .5] * 2, 'step': (tile // 2) / scale, 'tile': tile / scale,
            'correlation': grid}


def _weight_grid(agreement: dict) -> np.ndarray:
    """View 2's weight at the agreement map's tile centres: 0 to 1 as the correlation crosses `ACCEPT` to `AGREE`,
    1 where no tile was measured."""
    correlation = np.array([[np.nan if c is None else c for c in row] for row in agreement['correlation']], np.float64)
    return np.where(np.isnan(correlation), 1.0, np.clip((correlation - ACCEPT) / (AGREE - ACCEPT), 0.0, 1.0))


def view2_weight(agreement: dict, points) -> np.ndarray:
    """View 2's weight at `points` (n, 2) of view 1's original pixels: the tile centres' weights (`_weight_grid`)
    interpolated bilinearly, the outermost ones held beyond the grid."""
    weights = _weight_grid(agreement)
    grid = (np.asarray(points, np.float64).reshape(-1, 2) - agreement['origin']) / agreement['step']
    rows, columns = weights.shape
    x, y = np.clip(grid[:, 0], 0, columns - 1), np.clip(grid[:, 1], 0, rows - 1)
    x0, y0 = np.minimum(x.astype(int), max(columns - 2, 0)), np.minimum(y.astype(int), max(rows - 2, 0))
    x1, y1 = np.minimum(x0 + 1, columns - 1), np.minimum(y0 + 1, rows - 1)
    fx, fy = x - x0, y - y0
    return ((1 - fy) * ((1 - fx) * weights[y0, x0] + fx * weights[y0, x1])
            + fy * ((1 - fx) * weights[y1, x0] + fx * weights[y1, x1]))


def view2_weight_image(agreement: dict, size: tuple[int, int], source_size: tuple[int, int]) -> np.ndarray:
    """`view2_weight` at every pixel of view 1 resized from `source_size` to `size` (width, height; OpenCV's
    half-pixel convention, as `trogs26.detect.page.ScaleFrame`), as a float32 image."""
    weights = _weight_grid(agreement).astype(np.float32)
    factors = np.array(size, np.float64) / source_size
    # grid coordinate = ((pixel + .5) / factor - .5 - origin) / step
    matrix = np.array([[1 / (factors[0] * agreement['step']), 0,
                        (.5 / factors[0] - .5 - agreement['origin'][0]) / agreement['step']],
                       [0, 1 / (factors[1] * agreement['step']),
                        (.5 / factors[1] - .5 - agreement['origin'][1]) / agreement['step']]])
    return cv2.warpAffine(weights, matrix, tuple(size), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                          borderMode=cv2.BORDER_REPLICATE)


def refine(registration: Registration, levels, one: np.ndarray, two: np.ndarray, mask1: np.ndarray, scale: float,
           letter_height: float, size) -> tuple[list[Registration], list[dict]]:
    """`registration` after each of the local `levels` in turn, and what each found."""
    stages, found = [], []
    for tile_lh, reach_lh in levels:
        try:
            registration, level = local(registration, one, two, mask1, scale, letter_height, size, tile_lh, reach_lh)
        except ValueError as error:   # a spline whose inverse does not converge: keep the stage before it
            level = {'error': str(error)}
        stages.append(registration)
        found.append(level)
    return stages, found


def _measured(registration: Registration, one: np.ndarray, two: np.ndarray, mask1: np.ndarray, scale: float,
              letter_height: float) -> dict:
    """`measure`, or the error of a map whose inverse does not converge on the frame (not a candidate)."""
    try:
        return measure(registration, one, two, mask1, scale, letter_height)
    except ValueError as error:
        return {'error': str(error)}


def register(gray1: np.ndarray, gray2: np.ndarray, letter_height: float, fitted: Registration
             ) -> tuple[dict[str, Registration], dict]:
    """The registration after each stage ('affine', 'local1', ... one per level), the fitted one refined, the
    chosen one, and the diagnostics."""
    one, _, scale = picture(gray1, letter_height, COARSE_PX)
    two, _, _ = picture(gray2, letter_height, COARSE_PX)
    matrix, peak = coarse(two, one)
    matrix = to_original(matrix, scale)
    one, _, scale = picture(gray1, letter_height, FINE_PX)
    two, _, _ = picture(gray2, letter_height, FINE_PX)
    corrected, ecc = fine(two, one, to_scale(matrix, scale))
    affine = Registration('similarity', {'matrix': to_original(corrected, scale).tolist(), 'kind': 'affine'})
    one, mask1, scale = picture(gray1, letter_height, LOCAL_PX)
    two, _, _ = picture(gray2, letter_height, LOCAL_PX)
    size = [gray2.shape[1], gray2.shape[0]]
    stages, found = {'affine': affine}, {'peak': peak, 'ecc': ecc}
    images, levels = refine(affine, LEVELS, one, two, mask1, scale, letter_height, size)
    for level, (registration, what) in enumerate(zip(images, levels), 1):
        stages[f'local{level}'], found[f'local{level}'] = registration, what
    refined, levels = refine(fitted, LEVELS[1:], one, two, mask1, scale, letter_height, size)
    stages['refined'], found['refined_levels'] = refined[-1], levels
    candidates = {'fitted': fitted, 'refined': stages['refined'], 'images': images[-1]}
    found['measures'] = {name: _measured(reg, one, two, mask1, scale, letter_height)
                         for name, reg in candidates.items()}
    usable = [name for name in candidates if 'error' not in found['measures'][name]]
    if not usable:
        raise ValueError(f"no candidate map carries view 2 onto view 1: {found['measures']}")
    found['chosen'] = max(usable, key=lambda name: found['measures'][name]['median_correlation'])
    stages['chosen'] = candidates[found['chosen']]
    return stages, {**found, **found['measures']['images']}


def rewrite(record: dict, gray1: np.ndarray, gray2: np.ndarray) -> dict:
    """`record` with its map replaced by the one chosen on the images and that map's agreement map (module
    docstring)."""
    registration = record['registration']
    height = float(registration['diagnostics']['first_pass_letter_height_px'])
    stages, found = register(gray1, gray2, height, Registration.from_dict(registration))
    chosen = stages['chosen']
    one, mask1, scale = picture(gray1, height, LOCAL_PX)
    two, _, _ = picture(gray2, height, LOCAL_PX)
    images = {'chosen': found['chosen'], 'measures': found['measures'],
              'replaced': {'model': registration['model'], 'parameters': registration['parameters']},
              'agreement': agreement_map(chosen, one, two, mask1, scale, height)}
    return {**record, 'registration': {**registration, 'model': chosen.model, 'parameters': chosen.parameters,
                                       'diagnostics': {**registration['diagnostics'], 'images': images}}}


def _rewrite_page(job: tuple) -> dict:
    root, base, paths = job
    work, started, chosen = Work(Path(root)), time.perf_counter(), []
    gray1 = gray2 = None
    for path in map(Path, paths):
        record = json.loads(path.read_text())
        if 'images' not in record['registration']['diagnostics']:
            if gray1 is None:
                gray1, gray2 = (cv2.imread(str(work.image(base, v)), cv2.IMREAD_GRAYSCALE) for v in (1, 2))
                if gray1 is None or gray2 is None:
                    raise FileNotFoundError(f'missing image pair for {base}')
            record = rewrite(record, gray1, gray2)
            partial = path.with_name(path.name + '.partial')
            partial.write_text(json.dumps(record))
            partial.replace(path)
        chosen.append(record['registration']['diagnostics']['images']['chosen'])
    return {'base': base, 'chosen': chosen, 'seconds': round(time.perf_counter() - started, 1)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('--group', choices=('oof', 'new'), default='new')
    parser.add_argument('--splits', default='trogs26', help='comma-separated splits of the new pages')
    parser.add_argument('--jobs', type=int, default=4)
    parser.add_argument('--config', default='configs/pagenet_only_style_neural.json')
    args = parser.parse_args()
    work, cfg = Work.from_env(), config.load(args.config)
    cv2.setNumThreads(1)
    folds = data.folds(cfg['data']['folds'])
    if args.group == 'oof':
        chains = {base: [work.chain(k, 'oof', bases).det(base)] for k, bases in folds.items() for base in bases}
    else:
        bases = sorted(b for split in args.splits.split(',') for b in data.splits()[split])
        chains = {base: [work.chain(k, 'new', bases).det(base) for k in sorted(folds)] for base in bases}
    jobs = [(str(work.root), base, [str(p) for p in paths]) for base, paths in sorted(chains.items())]
    with ProcessPoolExecutor(args.jobs) as pool:
        for row in pool.map(_rewrite_page, jobs):
            print(json.dumps(row), flush=True)


if __name__ == '__main__':
    main()
