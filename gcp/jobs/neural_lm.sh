#!/bin/bash
# Neural character language model of the decoder (trogs26.lm.neural): `neural_lm.sh STAGE [TRAIN ARGS...]` trains a
# character transformer on the decontaminated external corpus lines of the sources of lm/open_clean (`train`;
# TRAIN ARGS are its options, e.g. --steps 12000), scores the 224 public transcripts out of fold with it, as it is and
# fine-tuned on the other four folds, alone and mixed with the chain and external PPM-C models (`bits`), and writes
# the decoder's fine-tuned models (`finetune`).
# Settings: CONFIG, the configuration of all three (default configs/pagenet_only_style_neural.json); SKIP_TRAIN=1
# skips `train` and scores and fine-tunes models/STAGE/base as given (an input).
# Inputs: open_text (the corpus line files and docs.tsv of the three families, public224.json), lm/open_clean,
# lm/public224_order12_exclude_f0 ... lm/public224_order12_exclude_f4 (and models/STAGE/base with SKIP_TRAIN=1).
# Outputs (--outputs): models/STAGE (base: model.pt, config.json, log.json; f0 ... f4 and all) and neural_lm/STAGE
# (bits.json, letters_fK.npz). Run by launchers/gcp.py or launchers/aws.py with TROGS26_WORK=/work.
set -euo pipefail
STAGE=${1:?usage: neural_lm.sh STAGE [TRAIN ARGS...]}
shift
CONFIG=${CONFIG:-configs/pagenet_only_style_neural.json}
if [ "${SKIP_TRAIN:-0}" = 1 ]; then
    [ -f "/work/models/$STAGE/base/model.pt" ] || { echo "SKIP_TRAIN=1 needs models/$STAGE/base (an input)" >&2; exit 2; }
else
    python -m trogs26.lm.neural train --root /work/open_text --out "/work/models/$STAGE/base" --config "$CONFIG" "$@"
fi
python -m trogs26.lm.neural bits --root /work/open_text --model "/work/models/$STAGE/base" --lm-dir /work/lm \
    --out "/work/neural_lm/$STAGE" --config "$CONFIG"
python -m trogs26.lm.neural finetune --root /work/open_text --model "/work/models/$STAGE/base" \
    --bits "/work/neural_lm/$STAGE/bits.json" --out "/work/models/$STAGE" --config "$CONFIG"
