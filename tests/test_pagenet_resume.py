"""The page network's epoch checkpoint (`train.fit(resume=...)`, `train.train_fold`): a training interrupted after an
epoch and run again goes on exactly as the uninterrupted one does, and a checkpoint of another run is refused."""
from __future__ import annotations

import dataclasses
from pathlib import Path

import numpy as np
import pytest
import torch
from torch import nn

from trogs26.layout import Work
from trogs26.pagenet import model as net
from trogs26.pagenet import pages, train

AUGMENT = {'gain': 0.3, 'bias': 0.1, 'rotation_degrees': 8, 'scale': (0.9, 1.1), 'shift': 0.05,
           'erase': {'probability': 0.5, 'area': (0.05, 0.2)},
           'relief': {'rig': 10, 'tilt': 0.1, 'fade': 0.3, 'depth': (0.8, 1.2), 'blur': 0.0, 'noise': 0.01}}
CFG = {'neighbours': 4, 'v_weight': 2.0, 'window': 24, 'core': 8, 'epochs': 3, 'windows_per_step': 2,
       'lr_backbone': 1e-3, 'lr_head': 1e-3, 'weight_decay': 0.01, 'warmup': 0.1, 'drop_path': 0.0, 'mask_prob': 0.25,
       'reader_weight': 0.5, 'augment': AUGMENT, 'label_iou': 0.4}
ARCH = {'node_dim': len(pages.NODE), 'pair_dim': len(pages.PAIR), 'classes': 3, 'd': 12, 'layers': 1, 'heads': 2,
        'dropout': 0.1}
SEED = 7
CORPUS = train.Corpus  # the class itself: a test replaces train.Corpus


class _Backbone(nn.Module):
    """Stands in for the encoder: a class token and four patch tokens per crop, from the crop's mean, under the dropout
    whose draws the real encoder's stochastic depth stands for."""
    config = type('Config', (), {'hidden_size': 8, 'num_register_tokens': 0})()

    def __init__(self):
        super().__init__()
        self.scale = nn.Parameter(torch.ones(()))
        self.drop = nn.Dropout(0.3)

    def forward(self, pixel_values):
        tokens = pixel_values.mean((1, 2, 3))[:, None, None] * torch.arange(1.0, 6.0)[None, :, None] * self.scale
        return type('Output', (), {'last_hidden_state': self.drop(tokens.expand(len(pixel_values), 5, 8))})()


class Interrupted(Exception):
    """The machine is reclaimed."""


def interrupted_at(epoch: int):
    """A `log` that raises on the line of epoch `epoch`, which `fit` writes after the epoch's checkpoint is submitted."""
    def log(line: str) -> None:
        if line.startswith(f'epoch {epoch}:'):
            raise Interrupted
    return log


def _record(rows: int, columns: int) -> dict:
    boxes = []
    for row in range(rows):
        for column in range(columns):
            cx, cy = 20 + 12 * column, 30 + 40 * row + 0.3 * column
            boxes.append({'id': len(boxes), 'quad': [[cx - 5, cy - 10], [cx - 5, cy + 10], [cx + 5, cy + 10],
                                                     [cx + 5, cy - 10]],
                          'score': 0.9, 'p_letter': 0.9 - 0.01 * len(boxes),
                          'view_support': {'pack': 0.9, 'mono1': None, 'mono2': None}})
    return {'boxes': boxes, 'letter_height_px': 20.0, 'registration': {'inlier_fraction': 0.99}}


def make_corpus() -> train.Corpus:
    """Two pages of 24 and 18 tokens: five windows an epoch, three optimizer steps."""
    rng, built = np.random.default_rng(0), []
    for i, (rows, columns) in enumerate([(3, 8), (3, 6)]):
        page = pages.build(_record(rows, columns), f'page{i}')
        target = rng.integers(0, 3, len(page)).astype(np.int64)
        reader = np.where(rng.random(len(page)) < 0.8, target, -1).astype(np.int64)
        built.append(dataclasses.replace(page, target=target, reader_target=reader))
    sizes = [len(page) for page in built]
    corpus = CORPUS.__new__(CORPUS)
    corpus.pages = built
    corpus.offsets = np.concatenate([[0], np.cumsum(sizes)]).astype(np.int64)
    corpus.crops = np.random.default_rng(1).integers(0, 256, (sum(sizes), 3, 16, 16), dtype=np.uint8)
    return corpus


@pytest.fixture
def stubbed(monkeypatch):
    monkeypatch.setattr(net, 'from_pretrained', lambda directory, arch, drop_path: net.build(arch, _Backbone()))
    monkeypatch.setattr(train, 'normalisation', lambda directory, device: (torch.zeros(1, 3, 1, 1),
                                                                           torch.ones(1, 3, 1, 1)))


def run(corpus, *, cfg=CFG, arch=ARCH, seed=SEED, log=lambda line: None, **kwargs):
    return train.fit(corpus, cfg, arch, corpus.node_stats(), seed, Path('unused'), torch.device('cpu'), log, **kwargs)


def rows(history):
    return [{key: value for key, value in row.items() if key != 'seconds'} for row in history]


def assert_same_network(a: nn.Module, b: nn.Module) -> None:
    first, second = a.state_dict(), b.state_dict()
    assert list(first) == list(second)
    for key in first:
        assert torch.equal(first[key], second[key]), key


def test_a_run_interrupted_after_an_epoch_and_resumed_ends_exactly_as_the_uninterrupted_run_does(stubbed, tmp_path):
    corpus, resume = make_corpus(), tmp_path / 'resume.pt'
    straight, straight_history = run(corpus)
    with pytest.raises(Interrupted):
        run(corpus, log=interrupted_at(1), resume=resume)
    assert torch.load(resume, weights_only=True)['epoch'] == 1    # submitted before the line that interrupted
    assert not list(tmp_path.glob('*.partial'))                   # and no write outlived the interrupted run
    resumed, history = run(corpus, resume=resume)
    assert_same_network(straight, resumed)
    assert len(history) == CFG['epochs'] and rows(history) == rows(straight_history)
    assert history.resumed_after == [1] and straight_history.resumed_after == []


def test_a_run_interrupted_twice_records_both_resumes_and_still_ends_as_the_uninterrupted_run_does(stubbed, tmp_path):
    corpus, resume = make_corpus(), tmp_path / 'resume.pt'
    straight, straight_history = run(corpus)
    for epoch in (1, 2):
        with pytest.raises(Interrupted):
            run(corpus, log=interrupted_at(epoch), resume=resume)
    resumed, history = run(corpus, resume=resume)
    assert_same_network(straight, resumed)
    assert rows(history) == rows(straight_history) and history.resumed_after == [1, 2]


def test_writing_the_epoch_checkpoints_does_not_change_the_training(stubbed, tmp_path):
    corpus = make_corpus()
    plain, plain_history = run(corpus)
    checkpointed, history = run(corpus, resume=tmp_path / 'resume.pt')
    assert_same_network(plain, checkpointed)
    assert rows(history) == rows(plain_history) and history.resumed_after == []


def test_a_completed_run_leaves_the_checkpoint_of_its_last_epoch(stubbed, tmp_path):
    corpus, resume = make_corpus(), tmp_path / 'resume.pt'
    model, history = run(corpus, resume=resume)
    state = torch.load(resume, weights_only=True)
    assert state['epoch'] == CFG['epochs']
    assert [row['epoch'] for row in state['history']] == list(range(1, CFG['epochs'] + 1))
    assert [path.name for path in tmp_path.iterdir()] == ['resume.pt']
    final = model.state_dict()
    assert list(state['model']) == list(final)
    assert all(torch.equal(state['model'][key], final[key]) for key in final)    # after the last optimizer step


def test_a_run_resumed_from_its_last_epoch_trains_nothing_and_returns_that_network(stubbed, tmp_path):
    corpus, resume = make_corpus(), tmp_path / 'resume.pt'
    first, first_history = run(corpus, resume=resume)
    lines = []
    again, history = run(corpus, resume=resume, log=lines.append)
    assert_same_network(first, again)
    assert rows(history) == rows(first_history) and history.resumed_after == [CFG['epochs']]
    assert not [line for line in lines if line.startswith('epoch ')]


@pytest.mark.parametrize('change, field', [
    ({'seed': SEED + 1}, 'seed'),
    ({'cfg': {**CFG, 'epochs': 4}}, 'epochs'),
    ({'cfg': {**CFG, 'core': 6}}, 'plan_sizes'),
    ({'cfg': {**CFG, 'lr_head': 2e-3}}, 'recipe_sha256'),
    ({'arch': {**ARCH, 'dropout': 0.2}}, 'arch')])
def test_a_checkpoint_of_another_run_is_refused_naming_the_file_and_the_field(stubbed, tmp_path, change, field):
    corpus, resume = make_corpus(), tmp_path / 'resume.pt'
    run(corpus, resume=resume)
    before = resume.read_bytes()
    with pytest.raises(ValueError, match=f'resume.pt: its {field} '):
        run(corpus, resume=resume, **change)
    assert resume.read_bytes() == before


def truncated(path: Path) -> None:
    path.write_bytes(path.read_bytes()[:path.stat().st_size // 2])


def replaced_by_another_checkpoint(path: Path) -> None:
    torch.save({'model': {}}, path)


@pytest.mark.parametrize('damage, message', [
    (truncated, 'not a readable epoch checkpoint'),
    (replaced_by_another_checkpoint, 'not an epoch checkpoint of this trainer')])
def test_a_file_that_is_not_an_epoch_checkpoint_is_refused_naming_the_file(stubbed, tmp_path, damage, message):
    corpus, resume = make_corpus(), tmp_path / 'resume.pt'
    run(corpus, resume=resume)
    damage(resume)
    with pytest.raises(ValueError, match=f'resume.pt: {message}'):
        run(corpus, resume=resume)


# ------------------------------------------------------------------------------------------------------ train_fold
RECIPE = {**CFG, 'version': 'tiny', 'pretrained': 'org/tiny-encoder', 'pretrained_sha256': 'unused', 'seed_base': 40,
          'd': 12, 'layers': 1, 'heads': 2, 'dropout': 0.1, 'input': 'relit', 'crop_size': 16}
FOLDS = {0: ('a',), 1: ('b',)}
CROP = {'size': 16, 'scale': 1.6}


def fold_work(root: Path, monkeypatch) -> Work:
    """A work tree with the tiny encoder's files, whose corpus is the synthetic one."""
    work, corpus = Work(root), make_corpus()
    encoder = work.pretrained('tiny-encoder')
    encoder.mkdir(parents=True)
    for name in ('config.json', 'preprocessor_config.json', 'LICENSE.md'):
        (encoder / name).write_text(f'{name} of the encoder')
    monkeypatch.setattr(train, 'Corpus', lambda *args, **kwargs: corpus)
    monkeypatch.setattr(train.pretrained, 'check', lambda *args: None)
    return work


def test_a_network_trained_by_an_interrupted_and_resumed_train_fold_is_the_uninterrupted_networks(stubbed, tmp_path,
                                                                                                 monkeypatch):
    straight_work = fold_work(tmp_path / 'straight', monkeypatch)
    summary = train.train_fold(straight_work, FOLDS, 1, RECIPE, 'AB', CROP, torch.device('cpu'), log=lambda line: None)
    directory = straight_work.models('pagenet_tiny', 1)
    assert sorted(path.name for path in directory.iterdir()) == ['LICENSE.md', 'config.json', 'pagenet.pt',
                                                                 'preprocessor_config.json']    # no checkpoint left
    assert (directory / 'LICENSE.md').read_text() == 'LICENSE.md of the encoder' and 'resumed_after' not in summary

    work = fold_work(tmp_path / 'interrupted', monkeypatch)
    directory = work.models('pagenet_tiny', 1)
    with pytest.raises(Interrupted):
        train.train_fold(work, FOLDS, 1, RECIPE, 'AB', CROP, torch.device('cpu'), log=interrupted_at(2))
    assert (directory / 'resume.pt').is_file() and not (directory / 'pagenet.pt').exists()
    summary = train.train_fold(work, FOLDS, 1, RECIPE, 'AB', CROP, torch.device('cpu'), log=lambda line: None)
    assert summary['resumed_after'] == [2] and not (directory / 'resume.pt').exists()
    assert not list(directory.glob('*.partial'))
    found = torch.load(directory / 'pagenet.pt', weights_only=True)['model']
    expected = torch.load(straight_work.models('pagenet_tiny', 1) / 'pagenet.pt', weights_only=True)['model']
    assert list(found) == list(expected) and all(torch.equal(found[key], expected[key]) for key in found)
