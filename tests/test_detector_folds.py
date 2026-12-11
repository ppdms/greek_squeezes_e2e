"""The detectors' folds file: the 181 TRAIN squeezes, never the 224 public ones (validation and internal test are read
by every chain as new pages)."""
import pytest

from trogs26 import data, detect


def test_the_detectors_take_exactly_the_train_squeezes():
    folds = detect.detector_folds('data/folds_train181.json')
    assert sorted(data.all_bases(folds)) == sorted(data.splits()['train'])


def test_a_folds_file_with_validation_or_internal_test_squeezes_is_refused():
    with pytest.raises(SystemExit, match='not TRAIN squeezes'):
        detect.detector_folds('data/folds_public224.json')
