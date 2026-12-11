"""The nested out-of-fold choice (`trogs26.decode.nested`): each fold is read at the point the other folds prefer."""
from __future__ import annotations

import json

import pytest

from trogs26 import config, data
from trogs26.decode import nested
from trogs26.decode.sweep import combine
from trogs26.layout import Work

FOLDS = {0: ('a', 'b'), 1: ('c',), 2: ('d',)}


def sweep(errors: dict[str, dict[str, int]]) -> dict:
    """Scores of each squeeze at each point: the errors on view 1, none on view 2, 100 characters per view."""
    return {'scores': {b: {key: [e, 100, 0, 100] for key, e in per.items()} for b, per in errors.items()}}


def test_each_fold_is_read_at_the_point_with_the_fewest_errors_on_the_other_folds():
    s = sweep({'a': {'x': 1, 'y': 9}, 'b': {'x': 1, 'y': 9}, 'c': {'x': 9, 'y': 1}, 'd': {'x': 9, 'y': 0}})
    result = nested.nested(s, FOLDS, set(s['scores']))
    # fold 0 is read where c and d prefer (y: 1 against 18), folds 1 and 2 where the rest prefer (x: 11 against 18, 19)
    assert result.chosen == {0: 'y', 1: 'x', 2: 'x'}
    assert result.per_fold == {0: [18, 400], 1: [9, 200], 2: [9, 200]}
    assert (result.errors, result.chars) == (36, 800)


def test_ties_go_to_the_smaller_key_and_a_subset_counts_the_same_choices():
    s = sweep({'a': {'x': 2, 'y': 2}, 'b': {'x': 0, 'y': 0}, 'c': {'x': 1, 'y': 1}, 'd': {'x': 5, 'y': 3}})
    result = nested.nested(s, FOLDS, set(s['scores']))
    assert result.chosen[2] == 'x' and result.chosen[0] == 'y'
    assert nested.subset(s, FOLDS, result.chosen, {'a', 'd'}) == [2 + 5, 400]


def test_the_joint_grid_names_each_point_by_its_external_weight():
    assert nested.point(0.45, '0.50|1.00|1.00|0.70') == '0.45|0.50|1.00|1.00|0.70'


@pytest.mark.parametrize('folds', [
    [{'id': 0, 'bases': ['a']}, {'id': 1, 'bases': ['a']}],
    [{'id': 0, 'bases': ['a']}, {'id': 0, 'bases': ['b']}],
])
def test_ambiguous_training_partition_is_rejected(tmp_path, folds):
    path = tmp_path / 'folds.json'
    path.write_text(json.dumps({'folds': folds}))
    with pytest.raises(ValueError):
        data.folds(str(path))


@pytest.mark.parametrize('mistake', ['duplicate', 'wrong chain', 'wrong recipe', 'missing page'])
def test_complete_looking_sweep_cannot_hide_a_bad_worker_part(mistake):
    cfg = config.load('configs/pagenet_only_style_neural_oof_open30.json')
    pages = data.folds(cfg['data']['folds'])[0]
    part = {'fold': 0, 'scores': dict.fromkeys(pages, {}), 'config_digest': config.digest(cfg),
            'fallbacks': {}, 'seconds': 1.0}
    parts = [part]
    if mistake == 'duplicate':
        parts.append(part)
    elif mistake == 'wrong chain':
        part['fold'] = 1
    elif mistake == 'wrong recipe':
        part['config_digest'] = config.digest(config.load('configs/pagenet_only_style_neural.json'))
    else:
        del part['scores'][pages[-1]]
    with pytest.raises(ValueError):
        combine(cfg, 'P', [0], parts, 1.0)


def test_sweep_identity_not_inferred_from_page_names_or_order_of_runs(tmp_path):
    work = Work(tmp_path)
    scores = sweep({b: {'x': 1} for b in data.all_bases(FOLDS)})['scores']
    for w, run in nested.RUNS.items():
        path = work.run(run, 'oof')
        path.mkdir(parents=True)
        cfg = config.load(f'configs/pagenet_only_style_neural_oof_open{round(w * 100)}.json')
        (path / 'sweep_P.json').write_text(json.dumps({
            'scores': scores, 'config_digest': config.digest(cfg), 'fold_assignment': config.digest(data.fold_of(FOLDS))
        }))
    result = nested.joint_sweep(work, FOLDS, ['x'], nested.RUNS)
    assert result['scores']['d']['0.45|x'] == [1, 100, 0, 100]
    moved = {**FOLDS, 1: ('d',), 2: ('c',)}
    with pytest.raises(ValueError, match='fold assignment'):
        nested.joint_sweep(work, moved, ['x'], nested.RUNS)
    swapped = {**nested.RUNS, 0.3: nested.RUNS[0.45]}
    with pytest.raises(ValueError, match='recipe'):
        nested.joint_sweep(work, FOLDS, ['x'], swapped)
