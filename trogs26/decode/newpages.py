"""Decode the 50 TROGS-26 squeezes with every chain at the frozen operating point.

    TROGS26_WORK=<work> python -m trogs26.decode.newpages --variant P --run <run> [--parts 4 --jobs 8]

Writes runs/<run>/trogs26/f<k>/<variant>/<squeeze>_transcript.txt. Validation and internal-test squeezes
are part of the 224-page training set of these readers and language models; use decode.sweep for them.
"""
from __future__ import annotations

import argparse
import json
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed

import torch

from .. import config, data, fallbacks, provenance
from ..layout import Work
from ..score import transcript_name
from .decoder import chain_decoder, decode_page
from .search import Combo


def decode_chain(work: Work, cfg: dict, variant: str, fold: int, bases: list[str]) -> dict:
    """One final transcript per page, never a choice of candidates to be made by the scorer."""
    started = time.perf_counter()
    if set(bases).intersection(data.fold_of(data.folds(cfg['data']['folds']))):
        raise ValueError('final inference cannot evaluate pages used to train the all-public models')
    fallbacks.reset()
    decoder = chain_decoder(work, work.chain(fold, 'new', bases), cfg, variant)
    combo = Combo(**cfg['decode']['variants'][variant]['combo'])
    texts = {base: decode_page(decoder, base, [combo])[combo] for base in bases}
    return {'fold': fold, 'texts': texts, 'fallbacks': fallbacks.counts(),
            'seconds': round(time.perf_counter() - started, 1)}


def write_run(work: Work, cfg: dict, run: str, variant: str, parts: list[dict], seconds: float) -> None:
    bases = data.splits()['trogs26']
    names = {base: transcript_name(base) for base in bases}
    if len(set(names.values())) != len(bases):
        raise ValueError('two squeezes share an official transcript name')
    folds = data.folds(cfg['data']['folds'])
    expected = {(k, b) for k in folds for b in bases}
    received = Counter((part['fold'], b) for part in parts for b in part['texts'])
    if received.keys() != expected or any(n != 1 for n in received.values()):
        raise ValueError('expected one transcript per chain and test squeeze')
    split = work.run(run, 'trogs26')
    chain_seconds = Counter()
    for part in parts:
        k = part['fold']
        directory = split / f'f{k}' / variant
        directory.mkdir(parents=True, exist_ok=True)
        for base, text in part['texts'].items():
            (directory / names[base]).write_text(text, encoding='utf8')
        chain_seconds[k] += part['seconds']
    summary = provenance.summary(cfg, seconds, fallbacks.merge(*(p['fallbacks'] for p in parts)),
                                 variant=variant, squeezes={'trogs26': len(bases)},
                                 chain_seconds={k: round(s, 1) for k, s in chain_seconds.items()})
    (split.parent / f'decode_{variant}_trogs26.json').write_text(json.dumps(summary, indent=1))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('--config', default='configs/pagenet_only_style_neural.json')
    parser.add_argument('--variant', required=True)
    parser.add_argument('--run', required=True)
    parser.add_argument('--parts', type=int, default=1, help="parts each chain's pages are decoded in")
    parser.add_argument('--jobs', type=int, default=1, help='parts decoded at a time (processes)')
    args = parser.parse_args()
    if args.parts < 1:
        parser.error('--parts must be positive')
    cfg, work, started = config.load(args.config), Work.from_env(), time.perf_counter()
    bases = data.splits()['trogs26']
    folds = sorted(data.folds(cfg['data']['folds']))
    parts = []
    with ProcessPoolExecutor(args.jobs, initializer=torch.set_num_threads, initargs=(1,)) as pool:
        pending = [pool.submit(decode_chain, work, cfg, args.variant, k, bases[i::args.parts])
                   for k in folds for i in range(min(args.parts, len(bases)))]
        for done in as_completed(pending):
            part = done.result()
            parts.append(part)
            print(f'chain {part["fold"]}: {len(part["texts"])} squeezes, {part["seconds"]} s', flush=True)
    write_run(work, cfg, args.run, args.variant, parts, time.perf_counter() - started)


if __name__ == '__main__':
    main()
