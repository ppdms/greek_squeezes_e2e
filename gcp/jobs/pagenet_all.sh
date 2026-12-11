#!/bin/bash
# The page network on every fold: `pagenet_all.sh CONFIG` cuts the crop caches of CONFIG's recipe input for every
# public squeeze (current caches are kept), then trains CONFIG's page network (its `pagenet` recipe) on all the squeezes
# of CONFIG's `data.folds`, each through its own chain's out-of-fold detector records. It reads no page: the TROGS-26
# pages are read with this network by `pagenet_images_read.sh new`, through the registration chosen on the images.
# Inputs: annotations, pretrained/dinov3-vits16-pretrain-lvd1689m, chains/fK/oof/det of every chain and the public
# images.
# Outputs (--outputs): models/pagenet_<version>/all. Run by launchers/gcp.py with TROGS26_WORK=/work.
set -euo pipefail
CONFIG=${1:?usage: pagenet_all.sh CONFIG}
INPUT=$(python -c 'import sys; from trogs26 import config; print(config.load(sys.argv[1])["pagenet"]["input"])' "$CONFIG")
python -m trogs26.dino.stage crops --input "$INPUT" --group oof --jobs 4 --config "$CONFIG"
python -m trogs26.pagenet.stage train --all --config "$CONFIG"
