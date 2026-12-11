from pathlib import Path

import pytest

from trogs26 import score
from trogs26.layout import Work

ANNOTATION = """# baseline angle
0.0
# boxes
{boxes}
# transcript
{text}
# lines
# confidence
{confidence}
"""


def write_squeeze(work: Work, base: str, text: str, confidence: str) -> None:
    boxes = '\n'.join(f'{20 * i} 0 {20 * i + 10} 0 {20 * i + 10} 10 {20 * i} 10' for i in range(len(text)))
    work.annotations.mkdir(parents=True, exist_ok=True)
    for view in (1, 2):
        work.annotation(base, view).write_text(
            ANNOTATION.format(boxes=boxes, text=text, confidence=' '.join(confidence)))


def write_view(path: Path, text: str, n_boxes: int, confidence: str | None) -> None:
    """One annotation view; with no `confidence` it has no confidence section, as every public annotation."""
    boxes = '\n'.join(f'{20 * i} 0 {20 * i + 10} 0 {20 * i + 10} 10 {20 * i} 10' for i in range(n_boxes))
    tail = '' if confidence is None else f'# confidence\n{" ".join(confidence)}\n'
    path.write_text(f'# baseline angle\n0.0\n# boxes\n{boxes}\n# transcript\n{text}\n# lines\n{tail}')


def test_normalise_is_what_the_scorer_compares():
    assert score.normalise('A B\tC\nD') == 'ABC\nD'


def test_official_scores_match_per_view_scores_when_one_squeeze_name_prefixes_another(tmp_path):
    work = Work(tmp_path)
    write_squeeze(work, 'S_1', 'ABC', '110')  # Core letters: AB
    write_squeeze(work, 'S_10', 'ABC', '111')
    predictions = tmp_path / 'pred'
    predictions.mkdir()
    (predictions / 'S_1_transcript.txt').write_text('AC')
    (predictions / 'S_10_transcript.txt').write_text('ABC')
    assert score.squeeze_errors(work, 'S_1', 'AC') == [1, 2, 1, 2]
    assert score.squeeze_errors(work, 'S_10', 'ABC') == [0, 3, 0, 3]
    result = score.official_scores(predictions, work.annotations, ['S_1', 'S_10'])
    assert result['errors']['cer'] == 2 and result['chars']['cer'] == 10
    assert [row['err'] for row in result['per_squeeze']] == [2, 0]
    assert [(row['squeeze'], row['err'], row['char']) for row in result['per_view']] == \
        [('S_1', 1, 2), ('S_1', 1, 2), ('S_10', 0, 3), ('S_10', 0, 3)]
    assert result['missing'] == []


def test_missing_transcript_is_reported(tmp_path):
    work = Work(tmp_path)
    write_squeeze(work, 'S_1', 'ABC', '111')
    (tmp_path / 'pred').mkdir()
    result = score.official_scores(tmp_path / 'pred', work.annotations, ['S_1'])
    assert result['missing'] == ['S_1'] and result['errors']['cer'] == 6


def test_directory_score_covers_every_squeeze_of_the_ground_truth_and_rejects_stray_transcripts(tmp_path):
    work = Work(tmp_path)
    write_squeeze(work, 'S_1', 'ABC', '111')
    write_squeeze(work, 'S_2', 'DEF', '111')
    predictions = tmp_path / 'pred'
    predictions.mkdir()
    (predictions / 'S_1_transcript.txt').write_text('ABC')
    result = score.score_directory(predictions, work.annotations)
    assert result['missing'] == ['S_2']  # not left out of the totals
    assert (result['errors']['cer'], result['chars']['cer']) == (6, 12)
    (predictions / 'S_9_transcript.txt').write_text('X')
    with pytest.raises(ValueError, match='S_9_transcript.txt'):
        score.score_directory(predictions, work.annotations)


def test_official_scores_refuses_no_squeezes_and_a_squeeze_listed_twice(tmp_path):
    work = Work(tmp_path)
    write_squeeze(work, 'S_1', 'ABC', '111')
    (tmp_path / 'pred').mkdir()
    with pytest.raises(ValueError):
        score.official_scores(tmp_path / 'pred', work.annotations, [])
    with pytest.raises(ValueError, match='S_1'):
        score.official_scores(tmp_path / 'pred', work.annotations, ['S_1', 'S_1'])


def test_transcript_that_is_not_utf8_is_an_error_not_an_empty_prediction(tmp_path):
    work = Work(tmp_path)
    write_squeeze(work, 'S_1', 'ABC', '111')
    (tmp_path / 'pred').mkdir()
    (tmp_path / 'pred' / 'S_1_transcript.txt').write_bytes(b'AB\xff')
    with pytest.raises(UnicodeDecodeError):
        score.official_scores(tmp_path / 'pred', work.annotations, ['S_1'])


def test_views_that_disagree_in_letters_without_a_confidence_section_count_every_letter_confident_in_sweeps_only(
        tmp_path):
    work = Work(tmp_path)
    work.annotations.mkdir()
    write_view(work.annotation('S_1', 1), 'ABCD', 4, None)
    write_view(work.annotation('S_1', 2), 'ABCD', 3, None)  # one box fewer than letters, as IAS_27294's Rotation2
    (tmp_path / 'pred').mkdir()
    (tmp_path / 'pred' / 'S_1_transcript.txt').write_text('ABXD')
    assert score.squeeze_errors(work, 'S_1', 'ABXD') == [1, 4, 1, 4]
    with pytest.raises(AssertionError):
        score.official_scores(tmp_path / 'pred', work.annotations, ['S_1'])


def test_views_that_disagree_in_letters_with_a_confidence_section_are_an_error_in_both_scorers(tmp_path):
    work = Work(tmp_path)
    work.annotations.mkdir()
    write_view(work.annotation('S_1', 1), 'ABCD', 4, '1111')
    write_view(work.annotation('S_1', 2), 'ABCD', 3, '111')
    (tmp_path / 'pred').mkdir()
    (tmp_path / 'pred' / 'S_1_transcript.txt').write_text('ABCD')
    with pytest.raises(AssertionError):
        score.squeeze_errors(work, 'S_1', 'ABCD')
    with pytest.raises(AssertionError):
        score.official_scores(tmp_path / 'pred', work.annotations, ['S_1'])


def test_squeeze_with_merged_on_one_view_is_scored_officially_and_is_no_empty_reference_for_view_errors(tmp_path):
    work = Work(tmp_path)
    write_squeeze(work, 'S_1', 'ABC', '111')
    work.annotation('S_1', 2).rename(work.annotations / 'S_1_Merged_Rotation2_300dpi_letters.txt')
    (tmp_path / 'pred').mkdir()
    (tmp_path / 'pred' / 'S_1_transcript.txt').write_text('ABC')
    assert sorted(score.group_letters_files(work.annotations)) == ['S_1']
    result = score.official_scores(tmp_path / 'pred', work.annotations, ['S_1'])
    assert (result['errors']['cer'], result['chars']['cer']) == (0, 6)
    with pytest.raises(FileNotFoundError):
        score.squeeze_errors(work, 'S_1', 'ABC')
