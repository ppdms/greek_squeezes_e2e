"""Spot interruption handling (`trogs26.spot`) and the page network's mid-epoch resume."""
from __future__ import annotations

import os
import signal

import pytest
import torch

from trogs26 import spot
from trogs26.pagenet import model as net
from trogs26.pagenet import train
from tests import test_pagenet_resume as pnr


def test_spot_flag_file_and_signal(tmp_path, monkeypatch):
    flag = tmp_path / 'interrupt'
    pidf = tmp_path / 'pid'
    monkeypatch.setenv('TROGS26_SPOT_INTERRUPT_FILE', str(flag))
    monkeypatch.setenv('TROGS26_SPOT_PID_FILE', str(pidf))
    spot.reset()
    assert not spot.interrupted()
    spot.install()
    assert pidf.read_text().strip() == str(os.getpid())
    flag.write_text('1')
    assert spot.interrupted()
    flag.unlink()
    assert not spot.interrupted()
    os.kill(os.getpid(), signal.SIGUSR1)
    assert spot.interrupted()
    spot.reset()
    assert not spot.interrupted()


def test_pagenet_mid_epoch_spot_interrupt_resumes_identically(tmp_path, monkeypatch):
    monkeypatch.setattr(net, 'from_pretrained', lambda directory, arch, drop_path: net.build(arch, pnr._Backbone()))
    monkeypatch.setattr(train, 'normalisation', lambda directory, device: (torch.zeros(1, 3, 1, 1),
                                                                           torch.ones(1, 3, 1, 1)))
    flag = tmp_path / 'spot_flag'
    monkeypatch.setenv('TROGS26_SPOT_INTERRUPT_FILE', str(flag))
    monkeypatch.setenv('TROGS26_SPOT_PID_FILE', str(tmp_path / 'pid'))
    spot.reset()

    corpus = pnr.make_corpus()
    straight, straight_history = pnr.run(corpus)

    # Trigger Spot interruption right after the first optimizer step of epoch 1.
    orig_step = torch.optim.AdamW.step
    calls = {'n': 0}

    def interrupt_after_first_step(self, *args, **kwargs):
        out = orig_step(self, *args, **kwargs)
        calls['n'] += 1
        if calls['n'] == 1:
            flag.write_text('spot')
        return out

    resume = tmp_path / 'resume.pt'
    monkeypatch.setattr(torch.optim.AdamW, 'step', interrupt_after_first_step)
    with pytest.raises(SystemExit) as exc:
        pnr.run(corpus, resume=resume)
    assert exc.value.code == spot.EXIT_INTERRUPTED
    state = torch.load(resume, weights_only=True)
    assert state['epoch'] == 1 and state['mid_epoch']['next_first'] == pnr.CFG['windows_per_step']

    # Clear interruption and resume: must end bit-identical to uninterrupted run.
    flag.unlink()
    spot.reset()
    monkeypatch.setattr(torch.optim.AdamW, 'step', orig_step)
    resumed, history = pnr.run(corpus, resume=resume)
    pnr.assert_same_network(straight, resumed)
    assert pnr.rows(history) == pnr.rows(straight_history)
    assert history.resumed_after == [f"1@{pnr.CFG['windows_per_step']}"]
