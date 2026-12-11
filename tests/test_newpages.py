import pytest

from trogs26 import config, data
from trogs26.decode.newpages import decode_chain, write_run
from trogs26.layout import Work


@pytest.mark.parametrize('split', ['train', 'validation', 'internal_test'])
def test_final_reader_refuses_its_training_pages_before_opening_models(tmp_path, split):
    cfg = config.load('configs/pagenet_only_style_neural.json')
    with pytest.raises(ValueError, match='used to train'):
        decode_chain(Work(tmp_path), cfg, 'P', 0, data.splits()[split][:1])


def test_missing_member_cannot_be_filled_by_a_duplicate_chunk(tmp_path):
    cfg = config.load('configs/pagenet_only_style_neural.json')
    parts = [{'fold': k, 'texts': dict.fromkeys(data.splits()['trogs26'], 'ABC')}
             for k in data.folds(cfg['data']['folds'])]
    parts[-1] = parts[0]
    with pytest.raises(ValueError, match='one transcript'):
        write_run(Work(tmp_path), cfg, 'test', 'P', parts, 1)
    assert not (tmp_path / 'runs').exists()
