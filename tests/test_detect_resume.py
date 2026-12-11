"""Resuming the detector from a copy of its run taken at any moment (skipped where Ultralytics is not installed)."""
from __future__ import annotations

import shutil

import pytest
import torch

try:
    from ultralytics.models.yolo.obb import OBBTrainer
    from ultralytics.utils import torch_utils

    from trogs26.detect import train, trainer
except ImportError:
    pytest.skip('Ultralytics is not installed', allow_module_level=True)

pl = pytest.importorskip('polars')

COLUMNS = {  # Ultralytics' OBB results.csv columns after epoch and time: (value of epoch 1, factor per epoch)
    'train/box_loss': (1.23456789, .9), 'train/cls_loss': (.00123456789, 1.1), 'train/dfl_loss': (1e-05, 1.),
    'metrics/precision(B)': (1., 1.), 'metrics/recall(B)': (0., 1.), 'metrics/mAP50(B)': (.1234567, 1.05),
    'metrics/mAP50-95(B)': (.0123456789, 1.1), 'val/box_loss': (12.3456789, .97), 'val/cls_loss': (.5, .99),
    'lr/pg0': (.000123456789, .99), 'lr/pg1': (.000123456789, .99), 'lr/pg2': (1.23456789e-05, .99)}


def results_text(epochs: int, *, seconds: float = 61.2345678, nan_epoch: int | None = None) -> str:
    """The text of results.csv after `epochs` epochs, formatted like Ultralytics' `save_metrics`."""
    n = len(COLUMNS) + 2
    lines = [('%s,' * n % ('epoch', 'time', *COLUMNS)).rstrip(',')]
    for epoch in range(1, epochs + 1):
        values = [first * factor ** (epoch - 1) for first, factor in COLUMNS.values()]
        if epoch == nan_epoch:
            values[list(COLUMNS).index('metrics/mAP50(B)')] = float('nan')
        lines.append(('%.6g,' * n % (epoch, epoch * seconds, *values)).rstrip(','))
    return '\n'.join(lines) + '\n'


def results_read_by_ultralytics(text: str) -> dict:
    """`BaseTrainer.read_results_csv`, which fills the `train_results` of a checkpoint."""
    return pl.read_csv(text.encode(), infer_schema_length=None).to_dict(as_series=False)


def save_epoch(path, number: int, **attempt) -> None:
    """A stand-in for the stripped weights of epoch `number`: they carry the results of epochs 1..number, as the
    weights of a real epoch do (`attempt` is `results_text`'s seconds and nan_epoch, which tell attempts apart)."""
    torch.save({'train_results': results_read_by_ultralytics(results_text(number, **attempt))}, path)


def make_run(tmp_path, epoch: int, *, results: str | None = None, weights=None, stored=None,
             nan_epoch: int | None = None):
    """A run whose last.pt is epoch `epoch`: its results (default those of epochs 1..epoch) are stored in the
    checkpoint, `results.csv` exists when `results` is given, and `epochs/` holds the epoch numbers `weights`
    (default 1..epoch), each with the results of its own epoch. `nan_epoch` is the epoch with a NaN mAP50."""
    run = tmp_path / 'run'
    (run / 'weights').mkdir(parents=True)
    (run / 'epochs').mkdir()
    stored = results_read_by_ultralytics(results_text(epoch, nan_epoch=nan_epoch)) if stored is None else stored
    torch.save({'epoch': epoch - 1, 'train_results': stored}, run / 'weights' / 'last.pt')
    if results is not None:
        (run / 'results.csv').write_text(results)
    for number in (range(1, epoch + 1) if weights is None else weights):
        save_epoch(run / 'epochs' / f'epoch_{number:04d}.pt', number, nan_epoch=nan_epoch)
    return run


def names(directory) -> list[str]:
    return sorted(path.name for path in directory.iterdir())


def contents(directory) -> dict[str, bytes]:
    return {path.name: path.read_bytes() for path in directory.iterdir()}


def copy_instead_of_strip(source, target='', updates=None):
    shutil.copyfile(source, target)


def test_a_results_file_one_row_ahead_of_last_pt_is_cut_to_its_epoch_and_later_epoch_weights_are_removed(tmp_path):
    run = make_run(tmp_path, 3, results=results_text(4, seconds=70.), weights=range(1, 6))
    assert train._reconcile_run(run) == 3
    assert (run / 'results.csv').read_text() == results_text(3, seconds=70.)  # the file's own lines, not a rebuild
    assert names(run / 'epochs') == ['epoch_0001.pt', 'epoch_0002.pt', 'epoch_0003.pt']
    assert names(run) == ['epochs', 'results.csv', 'weights']


def test_partial_files_left_by_an_interrupted_write_are_removed(tmp_path):
    run = make_run(tmp_path, 2, results=results_text(2))
    (run / 'weights' / 'last.pt.partial').write_bytes(b'cut short')
    (run / 'epochs' / 'epoch_0002.pt.partial').write_bytes(b'cut short')
    (run / 'epochs' / 'epoch_0003.pt.partial').write_bytes(b'cut short')
    assert train._reconcile_run(run) == 2
    assert names(run / 'weights') == ['last.pt'] and names(run / 'epochs') == ['epoch_0001.pt', 'epoch_0002.pt']


def test_a_missing_results_file_is_rebuilt_byte_identical_to_what_ultralytics_wrote(tmp_path):
    original = results_text(5)
    run = make_run(tmp_path, 5)
    assert not (run / 'results.csv').exists()
    assert train._reconcile_run(run) == 5
    assert (run / 'results.csv').read_bytes() == original.encode()
    assert '0.00123457' in original and ',1e-05,' in original and ',12.3457,' in original  # the formats under test


def test_non_finite_results_are_rebuilt_as_ultralytics_wrote_them(tmp_path):
    original = results_text(4, nan_epoch=2)
    assert ',nan,' in original
    run = make_run(tmp_path, 4, nan_epoch=2)
    assert train._reconcile_run(run) == 4
    assert (run / 'results.csv').read_bytes() == original.encode()


@pytest.mark.parametrize('existing', [results_text(2), results_text(4)[:-7], ''],
                         ids=['fewer rows than the epoch', 'last row cut short', 'empty file'])
def test_a_results_file_that_does_not_reach_the_epoch_is_rebuilt_from_last_pt(tmp_path, existing):
    run = make_run(tmp_path, 4, results=existing)
    assert train._reconcile_run(run) == 4
    assert (run / 'results.csv').read_text() == results_text(4)
    assert not (run / 'results.csv.partial').exists()


def test_a_run_restored_after_its_last_epoch_has_the_complete_curve_the_selection_reads(tmp_path):
    run = make_run(tmp_path, 5)
    assert train._reconcile_run(run) == 5
    curve = train.read_curve(run / 'results.csv')
    assert train.select_epoch(curve, 5, 'best') == 5 and train.select_epoch(curve, 5, 3) == 3


def test_the_weights_of_the_last_epoch_are_made_from_last_pt_when_an_interruption_lost_them(tmp_path, monkeypatch):
    def strip(source, target='', updates=None):
        assert updates == {'training_epoch': 3}
        shutil.copyfile(source, target)

    monkeypatch.setattr(torch_utils, 'strip_optimizer', strip)
    run = make_run(tmp_path, 3, results=results_text(3), weights=[1, 2])
    assert train._reconcile_run(run) == 3
    assert (run / 'epochs' / 'epoch_0003.pt').read_bytes() == (run / 'weights' / 'last.pt').read_bytes()
    assert names(run / 'epochs') == ['epoch_0001.pt', 'epoch_0002.pt', 'epoch_0003.pt']


def test_a_missing_earlier_epoch_weights_file_is_an_error(tmp_path):
    run = make_run(tmp_path, 3, results=results_text(3), weights=[1, 3])
    with pytest.raises(ValueError, match=r'incomplete.*epochs \[2\] are missing'):
        train._reconcile_run(run)


@pytest.mark.parametrize('stored', [{}, results_read_by_ultralytics(results_text(2))],
                         ids=['no stored results', 'stored results of fewer epochs'])
def test_results_that_neither_the_file_nor_last_pt_hold_are_an_error(tmp_path, stored):
    run = make_run(tmp_path, 3, stored=stored)
    with pytest.raises(ValueError, match='incomplete'):
        train._reconcile_run(run)
    assert not (run / 'results.csv').exists()


def test_epoch_weights_of_the_attempt_of_last_pt_are_kept_untouched(tmp_path):
    run = make_run(tmp_path, 4, results=results_text(4, nan_epoch=3), nan_epoch=3)  # a column that turns to text
    before = contents(run / 'epochs')
    assert train._reconcile_run(run) == 4
    assert contents(run / 'epochs') == before


def test_stale_weights_of_the_last_epoch_are_made_again_from_last_pt(tmp_path, monkeypatch):
    monkeypatch.setattr(torch_utils, 'strip_optimizer', copy_instead_of_strip)
    run = make_run(tmp_path, 3, results=results_text(3))
    stale = run / 'epochs' / 'epoch_0003.pt'
    save_epoch(stale, 3, seconds=99.)  # the results of another attempt
    other_attempt = stale.read_bytes()
    assert train._reconcile_run(run) == 3
    assert stale.read_bytes() == (run / 'weights' / 'last.pt').read_bytes()
    assert stale.read_bytes() != other_attempt


def test_stale_weights_of_an_earlier_epoch_are_an_error(tmp_path):
    run = make_run(tmp_path, 4, results=results_text(4))
    for number in (2, 3):
        save_epoch(run / 'epochs' / f'epoch_{number:04d}.pt', number, seconds=99.)
    with pytest.raises(ValueError, match=r'epochs \[2, 3\] are from another attempt'):
        train._reconcile_run(run)


def test_epoch_weights_without_stored_results_cannot_be_checked_and_are_kept(tmp_path):
    run = make_run(tmp_path, 3, results=results_text(3))
    torch.save({'model': 'weights'}, run / 'epochs' / 'epoch_0002.pt')
    torch.save({'train_results': {}}, run / 'epochs' / 'epoch_0003.pt')
    before = contents(run / 'epochs')
    assert train._reconcile_run(run) == 3
    assert contents(run / 'epochs') == before


def test_nothing_is_checked_against_a_last_pt_that_carries_no_results(tmp_path):
    run = make_run(tmp_path, 3, results=results_text(3), stored={})
    for number in (2, 3):
        save_epoch(run / 'epochs' / f'epoch_{number:04d}.pt', number, seconds=99.)
    before = contents(run / 'epochs')
    assert train._reconcile_run(run) == 3
    assert contents(run / 'epochs') == before


@pytest.mark.parametrize('attempts, expected', [
    ([{'epochs': 30}, {'epochs': 0}, {'epochs': 12}], 42),
    ([], 0)], ids=['summed', 'no records'])
def test_the_epochs_trained_are_the_sum_over_the_recorded_attempts(attempts, expected):
    assert train._recorded_epochs(attempts) == expected


def make_trainer(tmp_path, epoch: int, stop_after: int | None = None) -> trainer.TileTrainer:
    """A TileTrainer with the attributes `save_model` uses, whose last.pt (epoch `epoch - 1`) holds old bytes."""
    (tmp_path / 'weights').mkdir()
    tile_trainer = object.__new__(trainer.TileTrainer)
    tile_trainer.last, tile_trainer.epoch = tmp_path / 'weights' / 'last.pt', epoch
    tile_trainer.epoch_dir, tile_trainer.stop_after = tmp_path / 'epochs', stop_after
    tile_trainer.last.write_bytes(b'the previous checkpoint')
    return tile_trainer


def test_a_checkpoint_write_that_fails_leaves_the_previous_last_pt_intact(tmp_path, monkeypatch):
    tile_trainer = make_trainer(tmp_path, 2)

    def cut_short(self):
        self.last.write_bytes(b'half a checkpoint')
        raise OSError('the instance is going away')

    monkeypatch.setattr(OBBTrainer, 'save_model', cut_short)
    monkeypatch.setattr(trainer, 'strip_optimizer', copy_instead_of_strip)
    with pytest.raises(OSError, match='going away'):
        tile_trainer.save_model()
    assert tile_trainer.last == tmp_path / 'weights' / 'last.pt'
    assert tile_trainer.last.read_bytes() == b'the previous checkpoint'
    assert not (tmp_path / 'epochs' / 'epoch_0003.pt').exists()


def test_a_checkpoint_is_written_aside_and_replaces_last_pt_whole(tmp_path, monkeypatch):
    tile_trainer = make_trainer(tmp_path, 2, stop_after=3)

    def write_aside(self):
        assert self.last.name == 'last.pt.partial'
        assert (self.last.parent / 'last.pt').read_bytes() == b'the previous checkpoint'  # a copy now is whole
        self.last.write_bytes(b'the new checkpoint')
        return True

    monkeypatch.setattr(OBBTrainer, 'save_model', write_aside)
    monkeypatch.setattr(trainer, 'strip_optimizer', copy_instead_of_strip)
    assert tile_trainer.save_model() is True
    assert tile_trainer.last.read_bytes() == b'the new checkpoint'
    assert names(tmp_path / 'weights') == ['last.pt']
    assert names(tmp_path / 'epochs') == ['epoch_0003.pt']
    assert (tmp_path / 'epochs' / 'epoch_0003.pt').read_bytes() == b'the new checkpoint'
    assert tile_trainer.stop is True
