"""Ground truth of one annotation view in the order the official scorer reads it, parsed with the organisers' code.

Callers pass one view's letters file (`work.annotation(base, view)`). Only squeezes whose annotations the run may read
are ever loaded: the page networks' labels come from the public squeezes, and no TROGS-26 annotation passes through
here.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import official


@dataclass
class GTSqueeze:
    """Ground truth of one view's letters file. GT ids are transcript (reading-order) indices: `letters[g]` is the
    letter of `quads[g]` (official `orderBoxes` order, which is the order the transcript is written in)."""
    letters: str
    quads: np.ndarray


def gt_squeeze(path: Path | str) -> GTSqueeze:
    """GT of the view whose letters file is `path` (boxes in that view's pixel frame). Raises if the rows it builds
    from the boxes differ from the official `getRowTranscript` of the file."""
    v2 = official.v2
    if not Path(path).is_file():  # the parser prints and returns an empty squeeze
        raise FileNotFoundError(f'no annotation {path}')
    gangle, boxes, transcript, lines = v2.readBoxFile(str(path), all_conf=True)
    letters = ''.join(transcript)
    boxes2 = v2.orderBoxes(boxes, gangle, lines)
    if not lines:
        rows, start = [], 0
        for line in transcript:
            rows.append(list(range(start, start + len(line))))
            start += len(line)
    else:
        _, ids = v2.getRowBoxes(boxes2, gangle=gangle)
        rows = [[int(i) for i in row] for row in ids]
    mine = '\n'.join(''.join(letters[g] for g in row) for row in rows)
    if v2.getRowTranscript(str(path), all_conf=True) != mine:
        raise AssertionError(f'reference reconstruction differs from getRowTranscript: {path}')
    quads = np.array([b.bd() for b in boxes2], dtype=np.float64).reshape(-1, 4, 2)
    return GTSqueeze(letters=letters, quads=quads)
