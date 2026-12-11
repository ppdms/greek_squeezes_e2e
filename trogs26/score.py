"""Scoring with the organisers' v2 scorer.

Two entry points over the same scorer:
- `view_errors`: Core errors of one transcript against one annotation view, cached. Decoding sweeps call it
  thousands of times, so it reads each annotation once instead of copying files per call, and counts the errors as
  the scorer does, the Levenshtein distance between the normalised prediction and `core_text`, without the rest of
  the scorer: its Opt alignment is a pure-Python quadratic DP (seconds for one transcript of IG_II2_2068_Merged,
  milliseconds here).
- `official_scores`: the scorer's own `run_evaluations` on one squeeze at a time, for reported scores. The
  scorer finds a squeeze's two annotation files by file-name prefix, which fails when one squeeze's name is the
  prefix of another's; a fresh directory per squeeze avoids that.

A squeeze whose annotations have no confidence section and whose letter counts disagree between views or with the
transcript cannot be scored by the scorer's own routine. `reference` counts its letters as all confident instead,
and `fallbacks` counts it. (Of the 224 public squeezes, only IAS_27294 is such a squeeze: its Rotation2 file has 230
boxes for 231 letters. No public file has a confidence section, so on the public squeezes Core and All coincide.)
`official_scores` has no substitute: it scores the TROGS-26 test squeezes, whose files all have a confidence
section, and the scorer's own error stands. An annotation that has a confidence section is never scored with the
substitute: its inconsistency is an error.

The scorer's parsers print and carry on when a file is absent or malformed, and `official` silences the prints, so
nothing here may treat an empty parse as a reference: a missing annotation, no squeeze to score, a squeeze scored
twice, or a transcript that is not UTF-8 raises instead of scoring a smaller or emptier set.
"""
from __future__ import annotations

import argparse
import json
import shutil
import tempfile
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path
from typing import NamedTuple

from rapidfuzz.distance import Levenshtein

from . import fallbacks, official
from .layout import Work

_LETTERS_SUFFIX = '_letters.txt'
_COUNT_FIELDS = ('err', 'char', 'all_err', 'all_char', 'opt_err', 'opt_char')


def transcript_name(base: str) -> str:
    """File name the scorer looks for a squeeze's transcript under; it names the squeeze by cutting `base` at
    `_Rotation` or `_Merged`."""
    return official.v2.clip_squeeze(base) + '_transcript.txt'


def normalise(text: str) -> str:
    """A transcript as the scorer compares it."""
    return official.v2.convert(text).upper().replace(' ', '').replace('\t', '')


class Reference(NamedTuple):
    """One annotation view as the scorer compares against: all letters and which of them are confident."""
    text: str
    confident: list[bool]


@lru_cache(maxsize=None)
def reference(work: Work, base: str, view: int) -> Reference:
    """Reference of `base`'s annotation view `view`: confident = confident in either view, as the scorer does.
    Both views' files must exist under the names `Work.annotation` gives: a squeeze whose files are named otherwise
    (TROGS-26 test squeezes with `Merged` on one view only, `IAS_27091_Merged_Rotation2` beside
    `IAS_27091_Rotation1`) is scored by `official_scores`, which finds files by `group_letters_files`."""
    v2 = official.v2
    paths = [work.annotation(base, v) for v in (1, 2)]
    for path in paths:
        if not path.is_file():  # the parsers would return an empty squeeze, a reference with no characters
            raise FileNotFoundError(f'no annotation {path} for squeeze {base!r}')
    text = v2.getRowTranscript(str(paths[view - 1]), all_conf=True)
    views = [v2.readBoxFile(str(path), all_conf=True, get_conf=True) for path in paths]
    try:
        assert len(views[0]) == len(views[1])
        confident = [a or b for a, b in zip(*views)]
        v2.evaluate('', text, confident)  # raises where the scorer would
    except AssertionError:
        if any(_has_confidence_section(path) for path in paths):
            raise AssertionError(f'{base}: confidence vectors of the two views disagree with the letters')
        fallbacks.note('scorer_all_confident', 1, f'{base} view {view}')
        return Reference(text, [True] * (len(text) - text.count('\n')))
    return Reference(text, confident)


@lru_cache(maxsize=None)
def view_errors(work: Work, base: str, view: int, text: str) -> tuple[int, int]:
    """Core (errors, characters) of transcript `text` against annotation view `view` of `base`."""
    ref = core_text(work, base, view)
    return Levenshtein.distance(normalise(text), ref), len(ref)


def squeeze_errors(work: Work, base: str, text: str) -> list[int]:
    """[errors, characters] of both views of `base`: [err1, chars1, err2, chars2]."""
    return [*view_errors(work, base, 1, text), *view_errors(work, base, 2, text)]


@lru_cache(maxsize=None)
def core_text(work: Work, base: str, view: int) -> str:
    """The text Core errors of annotation view `view` are counted against, normalised as the scorer does: its
    confident letters by row, rows left empty dropped."""
    ref = reference(work, base, view)
    rows = normalise(ref.text).split('\n')
    flags = iter(ref.confident)
    return '\n'.join(row for row in (''.join(c for c in r if next(flags)) for r in rows) if row)


# ----------------------------------------------------------------------------- official, one squeeze at a time
def group_letters_files(gt_dir: Path) -> dict[str, list[Path]]:
    """Squeeze -> its two letters files. The squeeze is the file name cut at `_Rotation` or `_Merged`
    (`IAS_27119_Merged_Rotation2` pairs with `IAS_27119_Rotation1`; `_Copy1` and `_Copy2` are distinct squeezes)."""
    groups: dict[str, list[Path]] = defaultdict(list)
    for path in sorted(gt_dir.iterdir()):
        if path.is_file() and path.name.endswith(_LETTERS_SUFFIX):
            if '_Rotation' not in path.name:
                raise ValueError(f'not a rotation letters file: {path.name}')
            groups[official.v2.clip_squeeze(path.name)].append(path)
    bad = {key: [p.name for p in files] for key, files in groups.items() if len(files) != 2}
    if bad:
        raise ValueError(f'squeezes without exactly two rotation files: {bad}')
    return dict(groups)


def _transcript_names(letters_name: str) -> list[str]:
    """Prediction file names the scorer tries for a letters file, in its order."""
    return [letters_name[:-len(_LETTERS_SUFFIX)] + '_transcript.txt', transcript_name(letters_name)]


def _has_confidence_section(path: Path) -> bool:
    text = path.read_text(encoding='utf-8', errors='replace')
    return sum(1 for line in text.splitlines() if line.startswith('#')) >= 5


def _stage_transcript(source: Path, target: Path) -> None:
    """Copy a prediction file for the scorer, which reads it as UTF-8 and scores an unreadable one as empty."""
    data = source.read_bytes()
    data.decode('utf-8')
    target.write_bytes(data)


def _row(name: str, counts: tuple, missing: bool) -> dict:
    err, all_err, opt_err, char, all_char, opt_char = counts
    return {'file': name, 'err': int(err), 'char': int(char), 'all_err': int(all_err), 'all_char': int(all_char),
            'opt_err': int(opt_err), 'opt_char': int(opt_char), 'missing_prediction': missing}


def _score_squeeze(files: list[Path], pred_dir: Path) -> list[dict]:
    """The scorer's `run_evaluations` on the two files of one squeeze, staged in fresh directories."""
    v2 = official.v2
    missing = {p.name: not any((pred_dir / n).is_file() for n in _transcript_names(p.name)) for p in files}
    with tempfile.TemporaryDirectory(prefix='trogs26_score_') as tmp:
        gt_tmp, pred_tmp = Path(tmp) / 'gt', Path(tmp) / 'pred'
        gt_tmp.mkdir()
        pred_tmp.mkdir()
        for path in files:
            shutil.copy2(path, gt_tmp / path.name)
            for name in _transcript_names(path.name):
                if (pred_dir / name).is_file() and not (pred_tmp / name).exists():
                    _stage_transcript(pred_dir / name, pred_tmp / name)
        *_, n_err, n_all_err, n_opt_err, n_char, n_all_char, n_opt_char, names = \
            v2.run_evaluations(str(pred_tmp), str(gt_tmp))
    return [_row(name, (n_err[i], n_all_err[i], n_opt_err[i], n_char[i], n_all_char[i], n_opt_char[i]),
                 missing[name]) for i, name in enumerate(names)]


def official_scores(pred_dir: Path, gt_dir: Path, squeezes: list[str]) -> dict:
    """Official Core (`cer`), All (`all_cer`) and Opt (`opt_cer`) scores of the transcripts in `pred_dir` on
    `squeezes` (squeeze names as `group_letters_files` defines them), each squeeze scored on its own. `per_squeeze`
    sums the two views of a squeeze, `per_view` lists each view's counts (its letters file); `missing` lists the
    squeezes with a view that has no transcript (scored against an empty prediction, as the scorer does). `squeezes`
    must be non-empty and name each squeeze once."""
    if not squeezes:
        raise ValueError('no squeezes to score')
    repeated = sorted(key for key, n in Counter(squeezes).items() if n > 1)
    if repeated:
        raise ValueError(f'squeezes listed more than once: {repeated[:5]}')
    groups = group_letters_files(gt_dir)
    unknown = [key for key in squeezes if key not in groups]
    if unknown:
        raise KeyError(f'squeezes not in {gt_dir}: {unknown[:5]}')
    per_file = [{**row, 'squeeze': key} for key in squeezes for row in _score_squeeze(groups[key], pred_dir)]
    total: Counter = Counter()
    per_squeeze: dict[str, Counter] = defaultdict(Counter)
    for row in per_file:
        for field in _COUNT_FIELDS:
            total[field] += row[field]
            per_squeeze[row['squeeze']][field] += row[field]
    return {
        'errors': {'cer': total['err'], 'all': total['all_err'], 'opt': total['opt_err']},
        'chars': {'cer': total['char'], 'all': total['all_char'], 'opt': total['opt_char']},
        'cer': total['err'] / max(total['char'], 1),
        'all_cer': total['all_err'] / max(total['all_char'], 1),
        'opt_cer': total['opt_err'] / max(total['opt_char'], 1),
        'missing': sorted({row['squeeze'] for row in per_file if row['missing_prediction']}),
        'per_squeeze': [{'squeeze': key, **{f: int(c[f]) for f in _COUNT_FIELDS},
                         'cer': c['err'] / max(c['char'], 1), 'all_cer': c['all_err'] / max(c['all_char'], 1)}
                        for key, c in sorted(per_squeeze.items())],
        'per_view': per_file,
    }


def score_directory(pred_dir: Path, gt_dir: Path) -> dict:
    """`official_scores` of every squeeze of `gt_dir`, as the scorer scores every letters file of its ground-truth
    directory: a squeeze without a transcript in `pred_dir` (`<squeeze>_transcript.txt`) counts against an empty
    prediction and is listed in `missing`, so a run that lost transcripts cannot score a smaller set. A transcript
    no letters file looks for is an error: the scorer would ignore it."""
    groups = group_letters_files(gt_dir)
    wanted = {name for files in groups.values() for path in files for name in _transcript_names(path.name)}
    stray = sorted(p.name for p in pred_dir.glob('*_transcript.txt') if p.name not in wanted)
    if stray:
        raise ValueError(f'transcripts in {pred_dir} that match no squeeze of {gt_dir}: {stray[:5]}')
    return official_scores(pred_dir, gt_dir, sorted(groups))


def main() -> None:
    parser = argparse.ArgumentParser(description='Official scores of a directory of transcripts.')
    parser.add_argument('pred_dir', type=Path)
    parser.add_argument('gt_dir', type=Path, help='directory of the squeezes\' *_letters.txt annotation files')
    args = parser.parse_args()
    result = score_directory(args.pred_dir, args.gt_dir)
    print(json.dumps({k: v for k, v in result.items() if k not in ('per_squeeze', 'per_view')}, indent=1))
    if result['missing']:
        raise SystemExit(f"{len(result['missing'])} squeezes have no transcript and were scored as empty")


if __name__ == '__main__':
    main()
