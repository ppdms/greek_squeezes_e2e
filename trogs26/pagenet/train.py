"""Train one chain's page network on the other folds' detections, then read its own fold.

Chain `fold`'s network sees the squeezes outside fold `fold` through the detections their own chains produced out of
fold, so it learns from detections with the errors detections have at test time, and never sees fold `fold`.
The network on every fold (`fold` None) learns from the squeezes of every fold, each through its own chain's
out-of-fold detections; it has no fold to read out of fold, and reads only new pages (`infer.read_chain`).

A training example is a window of a page: the `window` tokens nearest a random seed token (by du^2 + (v_weight dv)^2),
whose `core` nearest carry the loss; the rest are there to be attended to. Each epoch draws about one window per
`core` tokens of every page. Every window token's crop goes through the encoder with gradients, so the whole network
is trained end to end on one loss: cross-entropy of the token classes on the core tokens, a share `mask_prob` of which
see a learned mask vector instead of their crop encoding and must be classified from their neighbours, plus
`reader_weight` times the cross-entropy of the encoder's own reader head against the reader classes. AdamW with
separate encoder and network rates, linear warmup then cosine decay, bf16 autocast, gradient clipping and brightness
and affine augmentation of the crops; fixed length, no checkpoint selection. All randomness derives from
`seed_base + fold` (the network on every fold: `seed_base` plus the number of folds).
`augment` (`dino.model.prepare`) holds the brightness and affine settings, `shift`, `erase` and `relief` (each window's
crops as another squeeze might show the same relief: other lights, a faded gradient component, depth, blur, noise).

An optimizer step takes `windows_per_step` windows. Their gradients are accumulated one window at a time, with each
loss normalised by the step's token counts, which is the same gradient as one batch of all of them, but needs only one
window's activations in memory. The encoder is the pretrained DINOv3 `pretrained` (pinned by `pretrained_sha256`).
Each encoder layer's residual branches are dropped with probability `drop_path` per crop while training (stochastic
depth, the usual regulariser of ViT fine-tuning).

`resume.pt`, beside `pagenet.pt`, is the epoch checkpoint: after every epoch the whole state of the run (network,
optimizer, schedule, random generators, the epochs' rows) is copied and written in the background, and the file is
deleted once the network is saved. A run that finds one continues after its epoch and goes on exactly as the
uninterrupted run would, up to GPU nondeterminism; a checkpoint of another seed, recipe, architecture or window plan
is a ValueError (`resume_identity`). A spot instance's interruption notice (`spot`) makes the run save its state at
once, within an epoch at an optimizer step, and exit; the next run continues from that step.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import pickle
import shutil
import sys
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from scipy.spatial import cKDTree

from .. import artifacts, spot
from ..dino import crops as dino_crops
from ..dino import pretrained
from ..dino.model import normalisation, prepare
from ..layout import Work
from . import model as net
from . import pages


class Corpus:
    """Tokens of many pages: their crops in one uint8 array, node features, geometry and targets. `crop` is config
    'dino.crop': the crop caches must have been cut with it from the very records the pages are built from."""

    def __init__(self, work: Work, fold_map: dict[int, tuple[str, ...]], cfg: dict, alphabet: str, crop: dict):
        self.pages: list[pages.Page] = []
        dets = {}
        for fold, bases in sorted(fold_map.items()):
            chain = work.chain(fold, 'oof', bases)
            for base in bases:
                dets[base] = (chain, artifacts.det_page(chain, base))
        sizes = [len(d['boxes']) for _, d in dets.values()]
        self.offsets = np.concatenate([[0], np.cumsum(sizes)]).astype(np.int64)
        size = cfg['crop_size']
        self.crops = np.empty((int(self.offsets[-1]), 3, size, size), np.uint8)
        for i, (base, (chain, det)) in enumerate(dets.items()):
            page = pages.with_targets(pages.build(det, base), det, work, alphabet, cfg)
            self.crops[self.offsets[i]:self.offsets[i + 1]] = dino_crops.load(chain, base, cfg['input'], crop)
            self.pages.append(page)

    def node_stats(self) -> dict:
        x = np.concatenate([p.node for p in self.pages]).astype(np.float64)
        return {'names': list(pages.NODE), 'mean': x.mean(0).tolist(), 'std': (x.std(0) + 1e-6).tolist()}


def standardise(node: np.ndarray, stats: dict) -> np.ndarray:
    return ((node - np.asarray(stats['mean'])) / np.asarray(stats['std'])).astype(np.float32)


def window_batch(corpus: Corpus, window: tuple[int, np.ndarray, int], cfg: dict, stats: dict, pin: bool) -> dict:
    """Tensors of one window (page index, its tokens nearest the seed first, core count); `pin`: page-locked."""
    pi, tokens, core = window
    page = corpus.pages[pi]
    u, v, w, h = page.u[tokens], page.v[tokens], page.w[tokens], page.h[tokens]
    idx = pages.neighbours(u, v, cfg['neighbours'], cfg['v_weight'])
    is_core = np.zeros(len(tokens), bool)
    is_core[:core] = True
    arrays = {'pixels': corpus.crops[corpus.offsets[pi] + tokens], 'node': standardise(page.node[tokens], stats),
              'idx': idx, 'pair': pages.pair_features(u, v, w, h, pages.logit(page.p[tokens]), idx),
              'target': page.target[tokens], 'reader_target': page.reader_target[tokens], 'core': is_core}
    out = {key: torch.from_numpy(value) for key, value in arrays.items()}
    return {key: value.pin_memory() for key, value in out.items()} if pin else out


def epoch_windows(corpus: Corpus, trees: list[cKDTree], cfg: dict, rng: np.random.Generator
                  ) -> list[tuple[int, np.ndarray, int]]:
    """About one window per `core` tokens of every page, shuffled."""
    windows = []
    for pi, page in enumerate(corpus.pages):
        n = len(page)
        size = min(cfg['window'], n)
        core = min(cfg['core'], size)
        for seed in rng.choice(n, max(1, round(n / core)), replace=False):
            _, tokens = trees[pi].query([page.u[seed], cfg['v_weight'] * page.v[seed]], k=size)
            windows.append((pi, np.atleast_1d(np.asarray(tokens, np.int64)), core))
    order = rng.permutation(len(windows))
    return [windows[i] for i in order]


# --------------------------------------------------------------------------------------------- epoch checkpoint
class History(list):
    """The rows of the epochs `fit` trained, one dict each; `resumed_after` lists, in order, the epochs after which the
    run was restored from its epoch checkpoint (empty for a run that was never interrupted)."""

    def __init__(self, rows=(), resumed_after=()):
        super().__init__(rows)
        self.resumed_after = list(resumed_after)


def save_atomically(obj, path: Path) -> None:
    """`torch.save(obj, path)` through `path` with `.partial` appended, then `os.replace`: a copy of `path` taken at any
    moment is the old file or the whole new one (the job's backup skips the partial name)."""
    partial = path.with_name(path.name + '.partial')
    torch.save(obj, partial)
    os.replace(partial, path)


def copy_atomically(source: Path, path: Path) -> None:
    """`shutil.copyfile(source, path)`, atomically as `save_atomically`."""
    partial = path.with_name(path.name + '.partial')
    shutil.copyfile(source, partial)
    os.replace(partial, path)


def resume_identity(cfg: dict, arch: dict, seed: int, plans: list, device: torch.device) -> dict:
    """What an epoch checkpoint must have been written by to continue this run: the seed, the epoch count, the number
    of windows of every epoch's plan (the plans themselves follow from the seed and the corpus), a digest of the
    recipe, the architecture, and the kind of device (the checkpoint holds that device's random generators)."""
    return {'seed': seed, 'epochs': cfg['epochs'], 'plan_sizes': [len(plan) for plan in plans],
            'recipe_sha256': hashlib.sha256(json.dumps(cfg, sort_keys=True, default=str).encode()).hexdigest(),
            'arch': arch, 'device': device.type}


def _copied(value):
    """`value` with its tensors copied to the CPU, its containers rebuilt as plain dict, list and tuple and its NumPy
    scalars made Python's: a snapshot that later steps cannot change, in the types `torch.load(weights_only=True)`
    reads."""
    if isinstance(value, torch.Tensor):
        return value.detach().to('cpu', copy=True)
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {key: _copied(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_copied(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_copied(item) for item in value)
    return value


RESUME_KEYS = {'identity', 'epoch', 'model', 'optimizer', 'scheduler', 'torch_rng', 'cuda_rng', 'numpy_rng',
               'history', 'resumed_after'}
OPTIONAL_RESUME_KEYS = {'mid_epoch'}


def epoch_state(identity: dict, epoch: int, model: net.PageNet, optimizer: torch.optim.Optimizer, scheduler,
                rng: np.random.Generator, history: History, device: torch.device,
                mid_epoch: dict | None = None) -> dict:
    """Everything `fit` needs to go on after `epoch` (or mid-epoch when `mid_epoch` is set), as a snapshot on the CPU
    (`_copied`) that a background thread can write while training goes on."""
    payload = {'identity': identity, 'epoch': epoch, 'model': model.state_dict(),
               'optimizer': optimizer.state_dict(), 'scheduler': scheduler.state_dict(),
               'torch_rng': torch.get_rng_state(),
               'cuda_rng': torch.cuda.get_rng_state_all() if device.type == 'cuda' else None,
               'numpy_rng': rng.bit_generator.state, 'history': history,
               'resumed_after': history.resumed_after}
    if mid_epoch is not None:
        payload['mid_epoch'] = mid_epoch
    return _copied(payload)


def load_resume(path: Path, identity: dict) -> dict:
    """The epoch checkpoint `epoch_state` wrote to `path`, if it is of this run (`resume_identity`); anything else, an
    unreadable file included, is a ValueError that names the file and, for another run's, the field that differs."""
    try:
        state = torch.load(path, map_location='cpu', weights_only=True)
    except (RuntimeError, EOFError, OSError, ValueError, pickle.UnpicklingError) as error:
        raise ValueError(f'{path}: not a readable epoch checkpoint ({error})') from error
    if not isinstance(state, dict) or not (RESUME_KEYS <= set(state) <= (RESUME_KEYS | OPTIONAL_RESUME_KEYS)):
        raise ValueError(f'{path}: not an epoch checkpoint of this trainer')
    for field, wanted in identity.items():
        found = state['identity'].get(field)
        if found != wanted:
            raise ValueError(f"{path}: its {field} {found!r} is not this run's {wanted!r}")
    epoch = state['epoch']
    expected_rows = list(range(1, epoch)) if 'mid_epoch' in state else list(range(1, epoch + 1))
    if not 1 <= epoch <= identity['epochs'] or [row['epoch'] for row in state['history']] != expected_rows:
        raise ValueError(f'{path}: its rows do not run through epochs 1..{epoch} of {identity["epochs"]}')
    return state


def restore(state: dict, model: net.PageNet, optimizer: torch.optim.Optimizer, scheduler,
            rng: np.random.Generator, device: torch.device) -> None:
    """Put a checkpoint `load_resume` returned back: network, optimizer, schedule and every random generator."""
    model.load_state_dict(state['model'])
    optimizer.load_state_dict(state['optimizer'])
    scheduler.load_state_dict(state['scheduler'])
    torch.set_rng_state(state['torch_rng'])
    if device.type == 'cuda':
        torch.cuda.set_rng_state_all(state['cuda_rng'])
    rng.bit_generator.state = state['numpy_rng']


def fit(corpus: Corpus, cfg: dict, arch: dict, stats: dict, seed: int, pretrained_dir: Path,
        device: torch.device, log=print, *, resume: Path | None = None) -> tuple[net.PageNet, History]:
    """Train the network; returns it in eval mode and the epochs' numbers (a `History`).

    `resume` is the epoch checkpoint's path. Setup runs as ever, so it draws the same random numbers; then, if the
    file exists, the run goes on after its epoch from the state it holds (`load_resume`, `restore`) as the
    uninterrupted run would, and `History.resumed_after` gains that epoch. After every epoch, once its last optimizer
    and schedule step is done, the state is copied (`epoch_state`) and a background thread writes it to `resume`
    atomically. The write of epoch e is awaited before epoch e + 1's copy is taken (a failed write raises there) and
    before `fit` returns or raises. A spot instance's interruption notice (`spot`) saves the state at once, after the
    optimizer step it arrives in (`History.resumed_after` then names epoch@window), and exits."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    model = net.from_pretrained(pretrained_dir, arch, cfg['drop_path']).to(device)
    normalise = normalisation(pretrained_dir, device)
    backbone = set(id(p) for p in model.backbone.parameters())
    optimizer = torch.optim.AdamW([
        {'params': list(model.backbone.parameters()), 'lr': cfg['lr_backbone']},
        {'params': [p for p in model.parameters() if id(p) not in backbone], 'lr': cfg['lr_head']},
    ], weight_decay=cfg['weight_decay'])
    trees = [cKDTree(np.stack([p.u, cfg['v_weight'] * p.v], 1)) for p in corpus.pages]
    per_step = cfg['windows_per_step']
    plans = [epoch_windows(corpus, trees, cfg, rng) for _ in range(cfg['epochs'])]
    steps = sum(math.ceil(len(plan) / per_step) for plan in plans)
    warmup = max(1, int(steps * cfg['warmup']))

    def rate(step: int) -> float:
        if step < warmup:
            return (step + 1) / warmup
        return 0.5 * (1 + math.cos(math.pi * (step - warmup) / max(1, steps - warmup)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, rate)
    autocast = torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == 'cuda')
    pin = device.type == 'cuda'
    identity = None if resume is None else resume_identity(cfg, arch, seed, plans, device)
    history, done, mid_resume = History(), 0, None
    if resume is not None and resume.is_file():
        state = load_resume(resume, identity)
        restore(state, model, optimizer, scheduler, rng, device)
        if 'mid_epoch' in state:
            done = state['epoch'] - 1
            mid_resume = state['mid_epoch']
            history = History(state['history'], [*state['resumed_after'], f"{state['epoch']}@{mid_resume['next_first']}"])
            log(f"{resume}: resumed mid-epoch {state['epoch']} at window {mid_resume['next_first']} of {len(plans[done])}")
        else:
            done = state['epoch']
            history = History(state['history'], [*state['resumed_after'], done])
            log(f'{resume}: resumed after epoch {done} of {len(plans)}')
    if resume is not None:
        spot.install()
    saving = None    # the write of the last epoch checkpoint
    with ThreadPoolExecutor(3) as pool, ThreadPoolExecutor(1) as saver:
        for epoch, plan in enumerate(plans[done:], done + 1):
            started = time.perf_counter()
            model.train()
            start_first = 0
            sums = torch.zeros(5, dtype=torch.float64, device=device)
            if mid_resume is not None:
                start_first = int(mid_resume['next_first'])
                sums = torch.tensor(mid_resume['sums'], dtype=torch.float64, device=device)
                mid_resume = None
            ahead = 2 * per_step
            pending = deque(pool.submit(window_batch, corpus, w, cfg, stats, pin)
                            for w in plan[start_first:start_first + ahead])
            for first in range(start_first, len(plan), per_step):
                step_windows = plan[first:first + per_step]
                batches = []
                for i in range(len(step_windows)):
                    batches.append(pending.popleft().result())
                    if first + i + ahead < len(plan):
                        pending.append(pool.submit(window_batch, corpus, plan[first + i + ahead], cfg, stats, pin))
                n_core = sum(int(b['core'].sum()) for b in batches)
                n_valid = sum(int((b['core'] & (b['reader_target'] >= 0)).sum()) for b in batches)
                optimizer.zero_grad(set_to_none=True)
                for batch in batches:
                    batch = {key: value.to(device, non_blocking=True) for key, value in batch.items()}
                    core = batch['core']
                    masked = core & (torch.rand(len(core), device=device) < cfg['mask_prob'])
                    with autocast:
                        visual = model.encode(prepare(batch['pixels'], device, normalise, cfg['augment']))
                        logits = model.context(visual, batch['node'], batch['idx'], batch['pair'], masked)
                        reader_logits = model.reader(visual)
                    target, reader_target = batch['target'], batch['reader_target']
                    loss_net = torch.nn.functional.cross_entropy(logits.float()[core], target[core], reduction='sum')
                    valid = core & (reader_target >= 0)
                    loss_reader = torch.nn.functional.cross_entropy(reader_logits.float()[valid], reader_target[valid],
                                                                    reduction='sum')
                    (loss_net / n_core + cfg['reader_weight'] * loss_reader / max(n_valid, 1)).backward()
                    with torch.no_grad():
                        right = (logits.argmax(1) == target)[core]
                        sums += torch.stack([x.double() for x in (loss_net.detach(), loss_reader.detach(),
                                                                      right.sum(), core.sum(), valid.sum())])
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                next_first = first + per_step
                if resume is not None and next_first < len(plan) and spot.interrupted():
                    if saving is not None:
                        saving.result()
                    save_atomically(epoch_state(identity, epoch, model, optimizer, scheduler, rng, history, device,
                                                mid_epoch={'next_first': next_first, 'sums': sums.cpu().tolist()}),
                                    resume)
                    log(f'spot interruption: saved mid-epoch {epoch} at window {next_first}/{len(plan)}')
                    sys.exit(spot.EXIT_INTERRUPTED)
            sums = sums.cpu().numpy()
            row = {'epoch': epoch, 'loss': sums[0] / sums[3], 'reader_loss': sums[1] / max(sums[4], 1),
                   'accuracy': sums[2] / sums[3], 'windows': len(plan), 'seconds': round(time.perf_counter() - started, 1)}
            history.append(row)
            if resume is not None:    # before `log`, which may raise: this epoch is then not lost
                if saving is not None:
                    saving.result()
                end_payload = epoch_state(identity, epoch, model, optimizer, scheduler, rng, history, device)
                if spot.interrupted():
                    save_atomically(end_payload, resume)
                    log(f'spot interruption: saved end-of-epoch {epoch}')
                    sys.exit(spot.EXIT_INTERRUPTED)
                saving = saver.submit(save_atomically, end_payload, resume)
            log(f"epoch {epoch}: loss {row['loss']:.4f} reader {row['reader_loss']:.4f} "
                f"accuracy {row['accuracy']:.4f} ({row['windows']} windows, {row['seconds']} s)")
        if saving is not None:
            saving.result()
    return model.eval(), history


def train_fold(work: Work, fold_map: dict[int, tuple[str, ...]], fold: int | None, cfg: dict, alphabet: str,
               crop: dict, device: torch.device, log=print) -> dict:
    """Train chain `fold`'s network, or with `fold` None the network on every fold, and save
    `models/pagenet_{version}/f{fold}/` (`all/`; see `model.py`); returns the training summary. `crop` is config
    'dino.crop', which the training pages' crop caches must have been cut with (`Corpus`).

    Training checkpoints every epoch to `resume.pt` in that directory and resumes from it (`fit`); the summary then
    holds `resumed_after`, the epochs it resumed after. The network and the files copied beside it are written
    atomically, and `resume.pt` is deleted once they are in place."""
    started = time.perf_counter()
    pretrained_dir = work.pretrained(cfg['pretrained'].split('/')[-1])
    pretrained.check(pretrained_dir, cfg['pretrained_sha256'])
    train_folds = {k: bases for k, bases in fold_map.items() if k != fold}
    corpus = Corpus(work, train_folds, cfg, alphabet, crop)
    stats = corpus.node_stats()
    arch = {'node_dim': len(pages.NODE), 'pair_dim': len(pages.PAIR), 'classes': len(alphabet) + 1,
            **{key: cfg[key] for key in ('d', 'layers', 'heads', 'dropout')}}
    prepared = time.perf_counter() - started
    name = 'every fold' if fold is None else f'fold {fold}'
    log(f'{name}: {len(corpus.pages)} training pages, {len(corpus.crops)} tokens, '
        f'{int(sum((p.target < len(alphabet)).sum() for p in corpus.pages))} letters ({prepared:.0f} s)')
    seed = cfg['seed_base'] + (len(fold_map) if fold is None else fold)
    directory = work.models(f"pagenet_{cfg['version']}", fold)
    directory.mkdir(parents=True, exist_ok=True)
    resume = directory / 'resume.pt'
    model, history = fit(corpus, cfg, arch, stats, seed, pretrained_dir, device, log, resume=resume)
    save_atomically({'model': {k: v.detach().cpu() for k, v in model.state_dict().items()}, 'arch': arch,
                     'node_stats': stats, 'fold': fold, 'alphabet': list(alphabet) + ['none'], 'recipe': cfg,
                     'pretrained': cfg['pretrained'], 'pretrained_sha256': cfg['pretrained_sha256']},
                    directory / 'pagenet.pt')
    for file in ('config.json', 'preprocessor_config.json', 'LICENSE.md'):
        copy_atomically(pretrained_dir / file, directory / file)
    resume.unlink(missing_ok=True)
    summary = {'fold': fold, 'version': cfg['version'], 'pages': len(corpus.pages), 'tokens': len(corpus.crops),
               'history': history, 'stage_seconds': {'prepare': round(prepared, 1),
                                                     'total': round(time.perf_counter() - started, 1)},
               'gpu': torch.cuda.get_device_name(0) if torch.cuda.is_available() else None}
    if history.resumed_after:
        summary['resumed_after'] = history.resumed_after
    return summary
