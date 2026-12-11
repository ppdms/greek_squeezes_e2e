#!/bin/bash
# Chain K's page network: `pagenet_fold.sh K CONFIG` trains it under CONFIG (its `pagenet` recipe) on the other
# folds of CONFIG's `data.folds`, then reads fold K out of fold. The crop caches of the recipe's input are cut first
# for every out-of-fold page from the public images (current caches are kept).
# A finished network is left alone: when its files, its reads and its receipt are all there, nothing is trained or
# read again (a stale `resume.pt` is removed). An interrupted training resumes from its last finished epoch
# (`resume.pt` beside the network, written by `pagenet.train.fit`) when the job is run again with the same CONFIG.
# Inputs: annotations, pretrained/dinov3-vits16-pretrain-lvd1689m, chains (every chain's calibrated out-of-fold
# detector records), the public images.
# Outputs (--outputs): models/pagenet_<version>/fK and chains/fK/oof/pagenet_<version>.npz. Run by launchers/gcp.py
# or launchers/aws.py with TROGS26_WORK=/work.
set -euo pipefail
K=${1:?usage: pagenet_fold.sh K CONFIG}
CONFIG=${2:?usage: pagenet_fold.sh K CONFIG}
RECIPE=$(python -c 'import sys; from trogs26 import config; r = config.load(sys.argv[1])["pagenet"]; print(r["input"], r["version"])' "$CONFIG")
read -r INPUT VERSION <<< "$RECIPE"
python -m trogs26.dino.stage crops --input "$INPUT" --group oof --jobs 4 --config "$CONFIG"
MODEL=$TROGS26_WORK/models/pagenet_$VERSION/f$K
FINISHED=1
for FILE in "$MODEL/pagenet.pt" "$MODEL/config.json" "$MODEL/preprocessor_config.json" "$MODEL/LICENSE.md" \
            "$TROGS26_WORK/chains/f$K/oof/pagenet_$VERSION.npz" "$MODEL/receipt.json"; do
    [ -f "$FILE" ] || FINISHED=0
done
if [ "$FINISHED" = 1 ]; then
    echo "pagenet_$VERSION fold $K: trained and read already (receipt.json); not training it again"
    rm -f "$MODEL/resume.pt"
else
    python -m trogs26.pagenet.stage train --fold "$K" --config "$CONFIG"
fi
