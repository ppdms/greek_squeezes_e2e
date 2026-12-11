"""The nested out-of-fold result and the operating point, from the out-of-fold sweeps of the three external weights.

    TROGS26_WORK=<work> python -m trogs26.decode.nested [--config configs/pagenet_only_style_neural.json]
                                                        [--runs 0.3:clean_open30,0.45:clean_open45,0.6:clean_open60]

Reads the sweeps runs/<run>/oof/sweep_P.json (`python -m trogs26.decode.sweep`, one per weight of the external
language model: Core errors and characters of every public squeeze, both views, at every point of the grid
`decode.variants.P.grid`) as one grid whose points are '<external weight>|<combo key>'. The operating point
(`lm.open.weight` and `decode.variants.P.combo`) must be its minimum over all 224 public squeezes. The nested result
reads each fold at the point with the fewest errors on the other four folds (ties: the smaller key), so no fold's
errors choose its own weights. Prints the operating point's totals and the nested result over all public squeezes and
over those without `Merged` in their name (each squeeze's errors as a subset of the same nested transcripts).
"""
from __future__ import annotations

import argparse
import json
from typing import NamedTuple

from .. import config, data
from ..layout import Work
from .search import Combo, grid_combos

VARIANT = 'P'
RUNS = {0.3: 'clean_open30', 0.45: 'clean_open45', 0.6: 'clean_open60'}  # external weight -> sweep run


def totals(scores: dict) -> dict[str, list[int]]:
    """combo key -> [errors, characters] over every squeeze and both views."""
    out: dict[str, list[int]] = {}
    for per_combo in scores.values():
        for key, (e1, c1, e2, c2) in per_combo.items():
            acc = out.setdefault(key, [0, 0])
            acc[0] += e1 + e2
            acc[1] += c1 + c2
    return out


def load_sweep(work: Work, run_name: str) -> dict:
    return json.loads((work.run(run_name, 'oof') / f'sweep_{VARIANT}.json').read_text())


def point(weight: float, key: str) -> str:
    """A point of the joint grid: external weight and combo key."""
    return f'{weight:.2f}|{key}'


def joint_sweep(work: Work, folds: dict[int, tuple[str, ...]], grid: list[str], runs: dict[float, str]) -> dict:
    """The sweeps of `runs` (external weight -> sweep run) as one: scores[base][point(weight, combo key)]; each must
    hold every squeeze of its recorded fold assignment at exactly the combo keys `grid`."""
    if runs.keys() != RUNS.keys():
        raise ValueError(f'expected one sweep per external weight: {sorted(RUNS)}')
    assignment = data.fold_of(folds)
    digest = config.digest(assignment)
    published = json.loads((config.REPO / 'paper/data/public_sweeps.json').read_text())
    keys = set(grid)
    scores: dict[str, dict] = {}
    for weight, run in runs.items():
        sweep = load_sweep(work, run)
        if sweep['scores'].keys() != assignment.keys():
            raise ValueError(f'sweep {run} does not cover the folds file')
        if any(per_combo.keys() != keys for per_combo in sweep['scores'].values()):
            raise ValueError(f'sweep {run} does not hold exactly the points of the grid')
        # Older archives predate per-worker receipts. Only the exact published matrices are identifiable.
        if 'fold_assignment' not in sweep:
            if digest != published['fold_assignment'] or config.digest(sweep['scores']) != published['scores'][f'{weight:.2f}']:
                raise ValueError(f'{run}: not a published score matrix for this fold assignment and weight')
        else:
            recipe = config.load(f'configs/pagenet_only_style_neural_oof_open{round(100 * weight)}.json')
            if sweep['fold_assignment'] != digest or sweep['config_digest'] != config.digest(recipe):
                raise ValueError(f'{run}: wrong fold assignment or OOF recipe for weight {weight}')
        for base, per_combo in sweep['scores'].items():
            scores.setdefault(base, {}).update({point(weight, key): v for key, v in per_combo.items()})
    return {'scores': scores}


class Nested(NamedTuple):
    """The nested result over some squeezes: each fold read at the point with the fewest errors on the other folds'
    squeezes of them (ties: the smaller key)."""
    errors: int
    chars: int
    chosen: dict[int, str]  # fold -> its point
    per_fold: dict[int, list[int]]  # fold -> [errors, characters]


def nested(sweep: dict, folds: dict[int, tuple[str, ...]], bases: set[str]) -> Nested:
    """The nested result over `bases` (`Nested`), both views."""
    fold_of = data.fold_of(folds)
    chosen, per_fold = {}, {}
    for k in sorted(folds):
        table = totals({b: s for b, s in sweep['scores'].items() if b in bases and fold_of[b] != k})
        key = chosen[k] = min(table, key=lambda c: (table[c][0], c))
        per_fold[k] = [0, 0]
        for b in sorted(bases):
            if fold_of[b] == k:
                e1, c1, e2, c2 = sweep['scores'][b][key]
                per_fold[k][0] += e1 + e2
                per_fold[k][1] += c1 + c2
    return Nested(sum(e for e, _ in per_fold.values()), sum(c for _, c in per_fold.values()), chosen, per_fold)


def subset(sweep: dict, folds: dict[int, tuple[str, ...]], chosen: dict[int, str], bases: set[str]) -> list[int]:
    """[errors, characters] of `bases` with each fold read at its `chosen` point: a subset of one nested result."""
    fold_of, out = data.fold_of(folds), [0, 0]
    for b in sorted(bases):
        e1, c1, e2, c2 = sweep['scores'][b][chosen[fold_of[b]]]
        out[0] += e1 + e2
        out[1] += c1 + c2
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('--config', default='configs/pagenet_only_style_neural.json')
    parser.add_argument('--runs', default=','.join(f'{w:g}:{r}' for w, r in RUNS.items()),
                        help='comma-separated <external weight>:<sweep run>')
    args = parser.parse_args()
    cfg, work = config.load(args.config), Work.from_env()
    runs = {float(w): r for w, r in (item.split(':') for item in args.runs.split(','))}
    folds = data.folds(cfg['data']['folds'])
    settings = cfg['decode']['variants'][VARIANT]
    grid = sorted(c.key for c in grid_combos(cfg['decode']['grids'][settings['grid']]))
    sweep = joint_sweep(work, folds, grid, runs)
    operating = point(cfg['lm']['open']['weight'], Combo(**settings['combo']).key)
    grid_totals = totals(sweep['scores'])
    if operating not in grid_totals:
        raise ValueError(f'the operating point {operating} is not a point of the swept grid')
    least = min(e for e, _ in grid_totals.values())
    if grid_totals[operating][0] != least:
        raise ValueError(f'configured operating point has {grid_totals[operating][0]} errors, minimum is {least}')
    public = nested(sweep, folds, set(sweep['scores']))
    no_merged = {b for b in sweep['scores'] if 'Merged' not in b}
    result = {
        'operating_point': {'point': operating, 'errors': grid_totals[operating][0],
                            'chars': grid_totals[operating][1]},
        'nested': {'errors': public.errors, 'chars': public.chars, 'chosen': public.chosen,
                   'per_fold': public.per_fold},
        'nested_subsets': {'without_merged': subset(sweep, folds, public.chosen, no_merged),
                           'merged': subset(sweep, folds, public.chosen, set(sweep['scores']) - no_merged)},
    }
    print(json.dumps(result, indent=1))


if __name__ == '__main__':
    main()
