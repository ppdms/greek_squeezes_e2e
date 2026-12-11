"""The page network stage refuses to read a page its network trained on."""
import pytest

from trogs26 import config, data
from trogs26.layout import Work
from trogs26.pagenet import infer, stage

CFG = config.load('configs/pagenet_only_style_neural.json')


@pytest.fixture
def reads(monkeypatch, tmp_path):
    calls = []
    monkeypatch.setattr(infer, 'read_chain', lambda work, chain, *args, **kwargs: calls.append(chain) or {})
    return calls, Work(tmp_path)


def test_the_network_trained_on_every_fold_reads_only_pages_outside_the_folds(reads):
    calls, work = reads
    with pytest.raises(ValueError, match='every fold'):
        stage.read(work, CFG, 0, 'new', ['trogs26', 'validation'], True)
    assert not calls
    stage.read(work, CFG, 0, 'new', ['trogs26'], True)
    assert [chain.bases for chain in calls] == [tuple(sorted(data.splits()['trogs26']))]


def test_a_chains_network_reads_new_pages_only_from_its_own_fold(reads):
    calls, work = reads
    folds = data.folds(CFG['data']['folds'])
    with pytest.raises(ValueError, match='without fold 0'):
        stage.read(work, CFG, 0, 'new', ['validation', 'internal_test'], False)
    assert not calls
    stage.read(work, CFG, 0, 'oof', [], False)
    assert [chain.bases for chain in calls] == [folds[0]]
