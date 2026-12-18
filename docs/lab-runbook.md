# Future authorized lab runbook

This is a checklist for a later, separately authorized environment. Nothing in this runbook has been executed against study data. Do not place data, manifests, split files, checkpoints, run outputs, or identifiers in Git.

## Facts to resolve before research preprocessing

- [ ] Select the fixed 40 nonempty-mask cases from the approved historical cohort. Do not add the 46 all-zero masks or eight unlabeled exams by guessing their status. An all-zero label is not automatically an adjudicated negative.
- [ ] Obtain lab-approved exact Dataset501_PRL membership and all five fold assignments. Confirm 31 development / 9 held-out membership; fold 0 has 24 train / 7 validation, folds 1–4 have 25 / 6. Confirm each development subject is validation exactly once. Do not rebuild splits from counts or a seed.
- [ ] Confirm the Dataset501 source; do not substitute Dataset502 (33/7) or Auto3DSeg's internal folds.
- [ ] Select one label source for every labeled case. The historical prepared-label paths are distinct from original masks; verify approval, voxel equivalence, provenance, and local SHA-256 before using either source. Never silently fall back to the raw label.
- [ ] Confirm each case's QSM, phase, and FLAIR physical coverage from its headers. Resolve the phase convention; wrapped radians are rejected. Record units and qform/sform geometry.
- [ ] Confirm access terms and lab authorization for a locally supplied encoder checkpoint. Record its hash and verify architecture/key coverage. Do not fetch gated files through this project.
- [ ] Allocate an OS-enforced read-only view for image and approved-label roots, plus a separate writable output area with sufficient dedicated space. Check actual memory, CPU/GPU, storage and scratch capacity before a case preflight.
- [ ] Confirm the historical nnU-Net version and protocol details if comparing with its reported validation results. Historical values are not thresholds or test results.

## Stage 1: code-only transfer and environment

Review the code and documentation locally, then move only that reviewed code to the authorized host. Keep Git remotes and publication out of this project. Install dependencies in a project-local Python 3.11 environment. The Mac `requirements-dev.txt` and Linux research dependencies are separate from any system Python or lab image; capture the actually resolved versions before training.

Run the offline tests and tiny synthetic demo first:

```sh
.venv/bin/python -m pytest -q
.venv/bin/python -m prl_faria demo --device cpu
.venv/bin/python -m prl_faria model-self-check --patch-size 32 32 64
```

The model check is random-initialized. It is not a pretrained checkpoint test. Stop if any test, safety check, or geometry assumption fails.

## Stage 2: prepare the approved metadata

Create a private research manifest outside the repository. It must use schema `prl-faria-manifest/v1`, `profile: research`, a configurable input root, named label roots, and one explicit record per selected exam. Each record must name `case_id`, `subject_key`, `exam`, exactly `qsm`/`phase`/`flair` image paths, and an explicit phase representation. A labeled record must name:

```json
{
  "label": {"root": "approved_labels", "path": "fictional/case/label.nii.gz"},
  "label_provenance": "fictional approval record and local digest"
}
```

Use fictional values in templates and documentation. Real manifests and IDs stay outside the code tree. The manifest validator reports only a redacted summary.

Prepare two exact split JSON files, a membership file, and protocol lock file. The lock schema is `prl-faria-protocol-lock/v1` and binds SHA-256 of membership, raw splits, and preprocessed splits. `validate_research_splits` also checks the required 31/9, fold sizes, complement relationship, no held-out overlap, and exactly-once development validation coverage. Both split files must be supplied to every research command.

## Stage 3: read-only preflight and one case

Mount or expose source roots read-only at the OS level. Confirm output is separate and has sufficient reserved space. After manually reviewing the selected development split, validate only metadata and preprocess one named development case:

```sh
python -m prl_faria manifest-check --manifest "$PRL_MANIFEST" --profile research
python -m prl_faria preprocess --manifest "$PRL_MANIFEST" --profile research --fold 0 --case-id "$DEV_CASE" --spacing A --output-root .local/prepared/fold-0 --raw-splits "$PRL_RAW_SPLITS" --preprocessed-splits "$PRL_PREPROCESSED_SPLITS" --membership "$PRL_MEMBERSHIP" --protocol-lock "$PRL_PROTOCOL_LOCK"
```

Check the exact selected case's header geometry, output shape, normalization statistics, label provenance, and native-grid inverse. Do not point this command at a held-out case. Then materialize the selected fold's development train/validation set to a disjoint output root. No automatic full-volume cohort copy or persistent cache is provided.

## Stage 4: development experiments

After the one-case check passes, run one fold using the authorized checkpoint. The trainer requires all selected fold cases prepared, runs the pinned 30 epochs and 250 optimizer updates per epoch, validates every third epoch and the final epoch, and checkpoints complete optimizer/scheduler/RNG state. Resume only from `latest.ckpt` inside the same run directory.

Run the same fold and settings with random initialization as a separate control. Repeat for all folds only after reviewing the first fold's resource use and outputs. Use both spacing configs only as distinct experiments. Keep output roots separate for initialization and spacing.

For each run, retain the local `run_record.json`, `best_validation.json`, history, and checkpoint. Review data manifest digest, split fingerprint, code digest, package versions, transform source commits, config, seed, fold, and checkpoint provenance. Use `aggregate-oof` only when all five runs match the exact split and manifest; it verifies each development subject appears exactly once.

## Stage 5: method lock before any held-out access

Choose the method using development OOF results only. Write a method lock JSON with these fields:

```json
{
  "schema": "prl-faria-method-lock/v1",
  "dataset": "Dataset501_PRL",
  "protocol_lock_sha256": "<sha256>",
  "split_fingerprint": "<sha256>",
  "config_sha256": "<canonical config sha256>",
  "initialization": "pretrained",
  "aggregation": "mean_logits_before_sigmoid",
  "probability_threshold": 0.5,
  "selected_by": "<reviewer>",
  "locked_at": "<timestamp>"
}
```

The config digest is SHA-256 of UTF-8 JSON for the fully resolved `RunConfig` dataclass, serialized with sorted keys and separators `(',', ':')`. JSON represents its tuples as arrays. Choose one spacing/init configuration and do not edit it after the hash is computed.

Then create a separate evaluation lock JSON containing schema `prl-faria-final-eval-lock/v1`, `authorized: true`, dataset, aggregation, protocol-lock digest, split fingerprint, method-lock file digest, config digest, exact SHA-256 values for fold checkpoints keyed `"0"` through `"4"`, and `approved_by` / `approved_at`. This is a prospective lock. The approval names and timestamps must be real lab approvals, not placeholders. Lock all five checkpoints before invoking final evaluation.

The held-out command requires both lock files and `--authorize-heldout-evaluation`. It checks these digests and fold metadata before opening any image or label. It uses the mean of five fold logits before sigmoid/threshold, inverse-maps to native QSM, and saves a local private report. Do not use held-out scores to change the selected model or method; a change requires a new independent evaluation authorization and protocol.

## Remaining risks

The real checkpoint, real manifest/label provenance, exact fold artifacts, phase representation, production dependency resolution, lab hardware capacity, and clinical output review all remain unverified. The synthetic test path establishes code behavior on fictional fixtures only.
