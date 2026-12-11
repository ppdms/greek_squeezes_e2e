# Reading Greek Squeezes with Page Networks

Letter detection, page-network reading and decoding for Greek epigraphic squeezes, on the TROGS-26 data (Text
Recognition of Greek Squeezes): 224 public squeezes with annotated transcripts and 50 test squeezes. A letter detector
proposes boxes on both views of a squeeze; two page networks read every box in the context of its neighbours, from
crops of the relief recovered from both views; a beam decoder with character language models turns their posteriors
into rows of text; ROVER merges the transcripts of the five chains. `paper/report.pdf` describes the method and its
evaluation (also at https://data.ppdms.gr/report.pdf).

Nested out of fold on the 224 public squeezes, with every group of related squeezes in one fold: 12,822 errors in
131,473 reference characters (CER 9.75%; the public annotation files mark no letter as uncertain, so the scorer counts
every boxed letter and Core, All and Opt coincide there; the operating point itself, chosen on all of them, makes
12,804, 9.74%; the squeezes without `Merged` in their name account for 7,955 errors in 96,628 characters, 8.23%). On
the 50 TROGS-26 squeezes, whose transcripts' hashes were recorded before they were scored with the organisers' scorer:
1,454 errors in 15,862 Core characters (Core CER 9.17%; All CER 12.33%; `paper/data/trogs26_score.json`). Nested
selection covers the decoder's weights only: the architecture, the training recipes, the registration, the search and
vote constants and the detector epoch (the best of chain 0 on its held-out fold-0 squeezes) were chosen on the public
squeezes, and every model except the page-network pair was trained with one seed.

## Layout

- `configs/` – `pagenet_only_style_neural.json`, the system; `pagenet_only_style_neural_oof.json`, the same system on
  the public folds, each fold read by the networks trained without it, and `pagenet_only_style_neural_oof_open{30,45,60}.json`,
  the same at each weight of the external language model; `style_mild_5_epochs.json` and `style_mild_15_epochs.json`,
  the training recipes of the two page networks.
- `data/` – the public squeezes by split, the TROGS-26 image names, the groups of related public squeezes
  (`related_public224.json`: copies, fragments and parts of one inscription, or a formulaic parallel) and the folds,
  which keep every group in one fold: `folds_public224.json`, all 224 public squeezes, for the page networks, the
  language models and every out-of-fold result; `folds_train181.json`, the same folds restricted to the 181 TRAIN
  squeezes, for the detectors.
- `trogs26/` – the package. `layout.py` defines the work tree every stage reads and writes (`TROGS26_WORK`).
  `detect/` holds the detectors; `registration.py` and `registration_images.py` map one view onto the other;
  `relief.py` and `dino/crops.py` cut the relit crops; `pagenet/` holds the page networks, `lm/` the language models
  and `decode/` the decoder (`decode/nested.py`: the nested result and the operating point); `rover.py` merges the
  chains and `score.py` scores with the organisers' scorer (`third_party/`, verbatim).
- `launchers/` – `aws.py` (GPU and CPU jobs on EC2 spot or on-demand instances, resumed from their checkpoints when an
  instance is reclaimed; `aws/`), `gcp.py` (the same jobs on Compute Engine; `gcp/`), both running the scripts in
  `gcp/jobs/`; `azure.py` (a pool of Azure VMs for the out-of-fold sweeps). "Where the results were computed" below
  says which ran what.
- `paper/` – the paper: `report.tex` (edited on Overleaf as `main.tex`) with `arxiv.sty`, `references.bib`, its figures
  (`figs/`, drawn from the run's work trees) and the page-network diagram (`diagram/pagenet.tex`, TikZ, with its crops);
  pdfLaTeX and BibTeX. `data/trogs26_score.json` is the TROGS-26 score. `publish.sh` builds the paper and puts it at
  https://data.ppdms.gr/report.pdf.
- `tests/`

## Environment

```
uv venv --python 3.11.15 .venv
uv pip install --python .venv/bin/python -e '.[dev]'
```

The paper needs TeX Live (pdfLaTeX, with `newtxtt`, `textgreek` and the GFS Artemisia fonts).

Every job ran torch 2.7.1 and the versions of the other packages that `pyproject.toml` pins. The GPU stages (detectors,
page networks, the neural character model) and the jobs that decode on AWS and Modal ran in the environment of
`gcp/requirements-gpu.txt` plus `gcp/requirements-gpu-nodeps.txt` (the CUDA 12.6 build of torch), which
`aws/startup.sh` and `gcp/startup.sh` install on each job's machine (CPython 3.11.18 on the AWS and Compute Engine
jobs; `--python 3.11.15` above is the workstation's); the sweeps on the Azure pool ran in the environment of `PINS` in
`launchers/azure.py` (the CPU build of torch 2.7.1), which it installs on the pool's VMs. The receipts do not record
library versions.

## Weights

Every model the system runs on a new squeeze is public, laid out as in the work tree, at
`hf://buckets/papadimas/greek_squeezes/trogs26/` (`MANIFEST.sha256` holds the sha256 of every file):

```
hf buckets sync hf://buckets/papadimas/greek_squeezes/trogs26 $TROGS26_WORK
```

- `models/pagenet_style_mild_5_epochs/` and `models/pagenet_style_mild_15_epochs/`: the page-network pair
  (`configs/style_mild_5_epochs.json`, `configs/style_mild_15_epochs.json`). `all/` is trained on all 224 public
  squeezes and reads new pages; `f{k}/` is trained on the public squeezes outside fold k of
  `data/folds_public224.json` and reads fold k.
- `models/detector/f{k}/`: the letter detector of chain k (YOLO26-L oriented boxes, epoch 87), trained on the TRAIN
  squeezes outside fold k of `data/folds_train181.json`, and `chains/f{k}/oof/det_raw/`: its raw out-of-fold records
  of the TRAIN squeezes, from which `python -m trogs26.detect.calibrate` fits that calibration again, with the TRAIN annotations.
- `detector/calibration.json`: the detector calibration every record goes through, the isotonic maps of chains 0-4,
  each fitted on the other folds' out-of-fold detections (sha256 `f46d6662…`; the records name its canonical digest,
  `9e48b760…`, as `calibration_sha256`).
- `lm/public224_order12[_exclude_f{k}]/`: PPM-C counts of the public transcripts (all 224, or without fold k), and
  `lm/open_clean/`: PPM-C counts of the openly licensed Greek text, decontaminated (step 5).
- `models/neural_lm_clean/`: the neural character model, `base/` trained on that text, `all/` fine-tuned on all 224
  public transcripts and `f{k}/` without fold k (step 6).

The receipts of the detectors and the page networks, and `lm.json` of the public-transcript counts, record the
configuration (with its digest) and the commit of the development repository they were trained from. They name the
configurations and the folds files by their development names (`configs/pagenet_only_style_neural_grouped.json`,
`configs/style_mild_5_epochs_grouped.json`, ...; `data/folds_public224_grouped.json` and
`data/folds_train181_grouped.json`, sha256 `b7aaea8c…` and `ae4e6d95…`), so a receipt's `config_digest` is not the
digest of this release's file: `configs/pagenet_only_style_neural.json` differs from the development one at the
receipts' commits in two values, `detector.train.use_epoch` (87 here, 59 there) and the neural weight `nn` of the
combo of variant P (0.7 here, 0.8 there; the receipts' override sets 0.7). A digest does reproduce from the
development repository's `configs/pagenet_only_style_neural.json` at the receipt's commit and the override the
receipt records. The release's two folds files assign every squeeze to the same fold as the development ones and
differ from them only in their metadata. A commit followed
by `+worktree:` and a digest (the detectors and the fold-wise page networks) is the commit with the development
working tree's files of that digest, which this repository does not hold; the receipt's `dirty` is false either way.
`lm/open_clean/lm.json` and `models/neural_lm_clean/*/config.json` record their sources, sizes and settings but no
configuration digest and no commit: `lm/open_clean` and `models/neural_lm_clean/base` were made by Compute Engine jobs
of 13 November 2026, both at commit `b08902b` of the development repository.

No model holds text of the PHI Greek inscriptions, whose terms do not allow redistribution. Step 5 reads a crawl of
them (its chunks and completion manifest as `trogs26/lm/phi.py` reads them; the crawler is not part of this
repository) for one measurement, the calibration of the decontamination thresholds; the corpora and models do not
depend on it.

The page networks derive from Meta's DINOv3 weights and carry the DINOv3 License (`LICENSE.md` beside each); the
detectors derive from Ultralytics' YOLO26 (AGPL-3.0).

## Known issues

- `lm/build.py` builds the character models' rows with the organisers' first (v1) row procedure, which lists 227
  letters twice (205 of them in `IG_II2_2068_Merged`); the scorer uses the second (v2). Building the rows with v2
  adds 10 public errors (12,804 to 12,814 at the operating point) and 2 test errors (Core 1,454 to 1,456). It is not
  fixed here, so that the release reproduces the reported numbers.

## Stage by stage

Every command runs in the repository with `TROGS26_WORK` set to the work tree; `SYS` is
`configs/pagenet_only_style_neural.json`, `V` each of `style_mild_5_epochs` and `style_mild_15_epochs`, `K` each chain
0-4. The GPU stages run as jobs, `python launchers/aws.py run NAME --inputs ... --outputs ... --cmd "..."` (or
`launchers/gcp.py run`), which run the committed tree on a fresh machine (`--help` of each); a job that reads the
TROGS-26 pages takes `--trogs26-images` (their images, which this repository does not hold, are copied from
`images/trogs26/` in the job's bucket). The decoding of step 7 ran as `launchers/aws.py` CPU jobs and on the Azure pool
(`launchers/azure.py sweep`); it also runs here.

1. **Detectors** (GPU, in a work tree of their own, `DETECTOR_WORK`): for every K, `python -m trogs26.detect.train
   --fold K --folds-file data/folds_train181.json`, then `python -m trogs26.detect.infer --fold K --folds-file
   data/folds_train181.json --group oof` and `... --group new --splits trogs26,validation,internal_test`; then
   `python -m trogs26.detect.calibrate --folds-file data/folds_train181.json`. Every chain keeps the weights of epoch
   `detector.train.use_epoch`, 87, the epoch of highest held-out mAP50-95 of chain 0 over the 100-epoch schedule (which
   `--epoch best` finds); `--stop` ends a chain's training there.
2. **Detector records** (CPU, seconds): `python -m trogs26.detect.frozen DETECTOR_WORK --group oof` and `...
   --group new --splits trogs26` copy the calibrated records into `chains/f{k}/{oof,new}/det/`, and
   `detector/calibration.json` beside them: every public squeeze goes to the chain of its fold of
   `data/folds_public224.json`, read by a detector that never saw it.
3. **Page networks** (GPU): `gcp/jobs/pagenet_fold.sh K configs/V.json` trains V without fold K
   (`models/pagenet_V/fK`); `gcp/jobs/pagenet_all.sh configs/V.json` trains it on all 224 (`models/pagenet_V/all`).
4. **Registration on the images** (GPU): `gcp/jobs/pagenet_images_read.sh oof configs/style_mild_5_epochs.json
   configs/style_mild_15_epochs.json` rewrites the out-of-fold records with the map chosen on the images (the tiles'
   shifts chosen jointly, `trogs26/registration_images.py`), detects again the pages that map changes, with view 2
   only where the two views agree through it, cuts their relit crops and reads each fold with its pair
   (`chains/f{k}/oof/pagenet_V_images.npz`); with `new` it does the same for the TROGS-26 pages with the pair trained
   on all 224 (`chains/f{k}/new/pagenet_V_all_images.npz`). Both rewrite `det/` in place and keep a copy in
   `det_images/`.
5. **Language models** (CPU): `python -m trogs26.lm.build` (the public transcripts, without each fold and all 224);
   `python -m trogs26.lm.open inputs --test-annotations DIR` (where the public and the TROGS-26 annotations are: the
   squeezes' letters, `references.json`, the only use of the test annotations), then `gcp/jobs/open_text.sh`:
   `download` (the sources at pinned revisions), `extract` (and the PHI crawl in `open_text/raw/phi`),
   `decontaminate --calibrate` (`trogs26/lm/decontaminate.py`: every squeeze's inscription dropped, every rare
   15-gram of a public or test squeeze cut out of all other text; the calibration measured on PHI) and `count`:
   `lm/open_clean`.
6. **Neural character model** (GPU): `gcp/jobs/neural_lm.sh neural_lm_clean` trains it on the decontaminated text
   of `lm/open_clean`'s sources, measures its fine-tuning length and writes `f{k}` and `all`.
7. **Operating point** (CPU): for each external weight W of 30, 45 and 60, `python -m trogs26.decode.sweep --variant
   P --config configs/pagenet_only_style_neural_oof_openW.json --run clean_openW` decodes every public squeeze out of
   fold under every point of the grid (lam, w, beta and the neural weight nn); `python -m trogs26.decode.nested` reads
   the three as one grid, checks that the configured point (`lm.open.weight` and `decode.variants.P.combo`) has the
   fewest errors over all 224, and gives the nested result, each fold read at the point with the fewest errors on the
   other four.
8. **TROGS-26** (CPU): `python -m trogs26.decode.newpages --variant P --run pagenet_only_style_neural`, then
   `python -m trogs26.rover --run pagenet_only_style_neural --split trogs26` (writes
   `runs/pagenet_only_style_neural/trogs26/rover/`).
9. **Scoring**: `python -m trogs26.score PRED_DIR GT_DIR` (the organisers' v2 Core errors over every squeeze of
   GT_DIR; a squeeze without a transcript counts as empty and the command exits non-zero).

## Where the results were computed

The numbers in the paper come from the stages above run as separate jobs, not on one machine:

- Amazon EC2 (`launchers/aws.py`): the detectors with their records on the public and the TROGS-26 pages, the
  detector calibration of the public folds, the page networks of the five chains and their reads on the images (step
  4, for both groups), the chains' PPM counts and neural fine-tunes (`gcp/jobs/neural_lm.sh` with `SKIP_TRAIN=1`), the
  sweeps of the public result (CPU jobs, `--machine c7i.8xlarge,m7i.8xlarge`, `python -m trogs26.decode.sweep --chunks
  12 --jobs 12`) and 8 of the ablation's 25 sweeps.
- The Azure pool (`launchers/azure.py sweep`): the other 17 of the ablation's sweeps.
- Compute Engine (`launchers/gcp.py`): the corpus of step 5 and the base model of step 6.
- Modal (its runner is not part of this repository): the page networks and the neural model trained on all 224 public
  squeezes, `lm/public224_order12`, and the decoding and ROVER of the TROGS-26 pages (step 8).
- The workstation: step 2, the calibration of the TROGS-26 run's detectors, the nested result and the scoring.

## Detector

`trogs26/detect/` trains chain k's letter detector (YOLO26-L oriented boxes, Ultralytics 8.4.186) and writes the
detector records every later stage reads. The GPU environment is `gcp/requirements-gpu.txt` plus
`gcp/requirements-gpu-nodeps.txt` (Ultralytics, installed without its own OpenCV requirement); the tests of the
Ultralytics side skip where it is not installed.

`train` needs the annotations and images of every squeeze of the folds file and `pretrained/yolo26l-obb.pt`, and writes
`models/detector/f{K}/{weights.pt,receipt.json}`; `infer` needs `models/detector/f{K}` and both images of each page
(no annotation) and writes `chains/f{K}/{oof,new}/det_raw/{base}.json`; `calibrate` needs every fold's out-of-fold raw
records and their annotations and writes `detector/calibration.json` and `chains/f{k}/{oof,new}/det/{base}.json`.
A training interrupted on a spot instance continues from its last epoch when run again (`trogs26/detect/train.py`).
`python -m trogs26.detect.<stage> --help` and the module docstrings give the details and the method.
