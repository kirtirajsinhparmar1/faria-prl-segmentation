# PRL segmentation with the FariaTeam encoder

This repository is a local, split-aware implementation for a future PRL experiment. The only completed experiment path here is synthetic. The research architecture, transfer-learning path, development-fold trainer, and separately gated held-out evaluator are implemented, but clinical performance and authorized pretrained weights have not been tested.

## Local setup

Use Python 3.11 and install only into this project's ignored `.venv`:

```sh
uv venv --python 3.11 .venv
uv pip install --python .venv/bin/python -e '.[dev]'
.venv/bin/python -m pytest -q
.venv/bin/python -m prl_faria demo --device cpu
```

The demo creates fictional NIfTI inputs under `.local/demo`, runs one update of a deliberately tiny demo-only network, reloads its checkpoint, predicts on both the labeled and unlabeled synthetic cases, writes native-grid NIfTI output, reloads it, and reports synthetic metrics. It does not instantiate or approximate the research architecture. Do not interpret its scores as clinical evidence.

The `tests/` suite is offline and uses generated arrays/NIfTI files. `ruff check src tests` checks style. After reviewing [the upstream audit](docs/upstream.md), install the pinned public training libraries into the same local environment to exercise the real network factory:

```sh
uv pip install --python .venv/bin/python -r requirements-research.txt
.venv/bin/python -m prl_faria model-self-check --patch-size 32 32 64
```

That check initializes random weights only. No gated checkpoint is downloaded or loaded. Research dependency installation and the real model check are not part of the synthetic demo.

## Commands

Run `python -m prl_faria --help` or `python -m prl_faria <command> --help` for flags. All generated artifacts must be below `.local/`; this directory is ignored by Git.

```sh
python -m prl_faria cpu-smoke
python -m prl_faria generate-synthetic --output-root .local/synthetic
python -m prl_faria manifest-check --manifest .local/synthetic/manifest.json --profile synthetic
python -m prl_faria synthetic-splits-check --split-file .local/synthetic/synthetic_splits.json
python -m prl_faria preprocess --manifest .local/synthetic/manifest.json --profile synthetic --output-root .local/prepared
python -m prl_faria demo --device cpu
```

The generated 31/9 synthetic split fixture is metadata only; the two synthetic NIfTI cases are unrelated to its subject IDs. Research commands accept only explicitly supplied Dataset501 files and never synthesize a research split.

Research commands require exact lab-approved inputs. They are intentionally not runnable with the synthetic split fixture. The examples below use environment variables and placeholders; they do not name a server or a real data path:

```sh
python -m prl_faria manifest-check --manifest "$PRL_MANIFEST" --profile research
python -m prl_faria preprocess --manifest "$PRL_MANIFEST" --profile research --fold 0 --case-id "$DEV_CASE" --output-root .local/prepared/fold-0
python -m prl_faria preprocess --manifest "$PRL_MANIFEST" --profile research --fold 0 --output-root .local/prepared/fold-0
python -m prl_faria train --manifest "$PRL_MANIFEST" --fold 0 --spacing A --initialization pretrained --encoder-checkpoint "$AUTHORIZED_LOCAL_CHECKPOINT" --prepared-root .local/prepared/fold-0 --run-dir .local/runs/fold-0 --raw-splits "$PRL_RAW_SPLITS" --preprocessed-splits "$PRL_PREPROCESSED_SPLITS" --membership "$PRL_MEMBERSHIP" --protocol-lock "$PRL_PROTOCOL_LOCK"
python -m prl_faria train --manifest "$PRL_MANIFEST" --fold 0 --spacing A --initialization pretrained --encoder-checkpoint "$AUTHORIZED_LOCAL_CHECKPOINT" --prepared-root .local/prepared/fold-0 --run-dir .local/runs/fold-0 --resume .local/runs/fold-0/latest.ckpt --raw-splits "$PRL_RAW_SPLITS" --preprocessed-splits "$PRL_PREPROCESSED_SPLITS" --membership "$PRL_MEMBERSHIP" --protocol-lock "$PRL_PROTOCOL_LOCK"
python -m prl_faria validate --manifest "$PRL_MANIFEST" --fold 0 --spacing A --checkpoint .local/runs/fold-0/best.ckpt --prepared-root .local/prepared/fold-0 --raw-splits "$PRL_RAW_SPLITS" --preprocessed-splits "$PRL_PREPROCESSED_SPLITS" --membership "$PRL_MEMBERSHIP" --protocol-lock "$PRL_PROTOCOL_LOCK"
python -m prl_faria predict --manifest "$PRL_MANIFEST" --case-id "$UNLABELED_DEV_CASE" --spacing A --checkpoint .local/runs/fold-0/best.ckpt --output-root .local/predictions --raw-splits "$PRL_RAW_SPLITS" --preprocessed-splits "$PRL_PREPROCESSED_SPLITS" --membership "$PRL_MEMBERSHIP" --protocol-lock "$PRL_PROTOCOL_LOCK"
python -m prl_faria aggregate-oof --manifest "$PRL_MANIFEST" --run-directories .local/runs/fold-0 .local/runs/fold-1 .local/runs/fold-2 .local/runs/fold-3 .local/runs/fold-4 --output .local/oof.json --raw-splits "$PRL_RAW_SPLITS" --preprocessed-splits "$PRL_PREPROCESSED_SPLITS" --membership "$PRL_MEMBERSHIP" --protocol-lock "$PRL_PROTOCOL_LOCK"
```

The first research preprocessing command is an explicitly selected development-only one-case preflight. The second materializes the selected fold's development train/validation cases. Both write only under `.local` and require the lab's input and approved-label roots to be OS-enforced read-only. The trainer has no test loader or test scoring path.

Held-out evaluation is a separate operation. It requires the explicit flag, a reviewed method record, a prospective evaluation lock, the exact split/protocol files, and the five locked checkpoints. The method record and evaluation lock formats are specified in [the lab runbook](docs/lab-runbook.md). This command has not been run here:

```sh
python -m prl_faria final-evaluate --manifest "$PRL_MANIFEST" --spacing A --initialization pretrained --fold-checkpoints .local/runs/fold-0/best.ckpt .local/runs/fold-1/best.ckpt .local/runs/fold-2/best.ckpt .local/runs/fold-3/best.ckpt .local/runs/fold-4/best.ckpt --method-lock "$PRL_METHOD_LOCK" --evaluation-lock "$PRL_EVALUATION_LOCK" --authorize-heldout-evaluation --output-root .local/final-evaluation --raw-splits "$PRL_RAW_SPLITS" --preprocessed-splits "$PRL_PREPROCESSED_SPLITS" --membership "$PRL_MEMBERSHIP" --protocol-lock "$PRL_PROTOCOL_LOCK"
```

The random-initialization control uses the same research architecture, training settings, and split. Run it as a separate configuration and lock its method independently. The final command is shown for future authorized work only; the held-out manifest entries, images, and labels were not opened during this Mac implementation.

## Design map

```text
explicit manifest + locked development splits
       │                 (metadata validation only)
       ▼
selected QSM / phase / FLAIR ── selected approved label root
       │                           │
       └──── validate NIfTI geometry and physical coverage
                           │
                           ▼
                RAS resampling + full-volume z-score
                           │
                           ▼
             pinned Asparagus train transforms/model
             whole and core logits with BCE + soft Dice
                           │
                           ▼
          average sliding-window logits, inverse map to QSM
                           │
                           ▼
           strict threshold, core overwrite, uint8 NIfTI
```

See [design and assumptions](docs/design-and-assumptions.md) for geometry, label semantics, privacy boundaries and test coverage. See [upstream source audit](docs/upstream.md) for pinned source links and intentional differences. The exact unresolved lab facts and safe future sequence are in [the lab runbook](docs/lab-runbook.md).

## Project map

- `src/prl_faria/manifest.py`, `safety.py`: explicit input selection, split locks, path boundaries and read-only checks.
- `geometry.py`, `normalization.py`, `preprocess.py`: NIfTI geometry, RAS resampling, transforms and local prepared arrays.
- `model.py`, `checkpoint.py`: pinned research factory and safe, audited local checkpoint loading.
- `losses.py`, `training.py`, `inference.py`, `metrics.py`: two-region training and native-grid evaluation.
- `evaluation.py`, `cli.py`: out-of-fold aggregation and separately authorized final evaluation.
- `synthetic.py`, `tests/`: deterministic synthetic fixtures and offline tests.
- `configs/`: shared defaults, spacing A/B, initialization and tiny synthetic profile.
