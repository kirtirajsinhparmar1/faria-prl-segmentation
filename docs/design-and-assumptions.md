# Design and assumptions

## Data flow

```mermaid
flowchart TD
    M[Explicit manifest] --> S[Validate exact split files and protocol lock]
    S --> D[Select one development fold]
    D --> R[Read selected QSM, phase, FLAIR and explicit label source]
    R --> G[Validate NIfTI geometry, units, forms and physical coverage]
    G --> P[Canonical RAS grid; cubic images, nearest labels]
    P --> N[Full-volume per-channel z-score]
    N --> T[Asparagus train transforms and resenc_unet_b]
    T --> L[Two logits: whole PRL and core]
    L --> I[Count-average overlapping logits]
    I --> V[Inverse resample probabilities to native QSM grid]
    V --> O[Strict threshold; write and reload uint8 NIfTI]
    O --> E[Development metrics and out-of-fold aggregation]
    E -. separate reviewed locks and authorization .-> H[Held-out evaluation]
```

The dashed edge is a separate CLI invocation. `train`, `validate`, `predict`, and OOF aggregation operate only on development membership. `final-evaluate` checks the reviewed split/protocol, method, configuration, and all five checkpoint hashes before it opens any NIfTI. No held-out data or authorization artifacts were supplied or inspected for this Mac build.

## Manifest and paths

The manifest names exactly three image channels in order: `qsm`, `phase`, `flair`. Each labeled case must explicitly name its label-root key, label path, and provenance. This lets the lab select a prepared approved label without silently falling back to an original mask. An absent label means unknown; an all-zero label remains a selected label and is not treated as an adjudicated negative.

Paths are relative to explicitly configured roots. Research roots must be OS-enforced read-only and disjoint from output. Traversal, symbolic links, aliases, output overlap, and writes outside the project `.local` output root are rejected. The research preprocessing command handles only the selected fold or one explicitly named case inside that fold; it does not glob a cohort.

## Geometry and preprocessing

- Only 3D NIfTI-1 is accepted. Data must be finite and use recognized spatial units; affine matrices must be invertible and non-conflicting qform/sform geometry is rejected.
- Phase representation is mandatory. Continuous processed or confirmed unwrapped phase is accepted. Wrapped radians are rejected because phase discontinuities are not a valid continuous intensity channel.
- The QSM image defines the native output shape and affine. Modalities and selected label must share physical coverage within the geometry tolerance, including voxel-edge corners; matching array dimensions are not enough.
- Images are mapped to canonical RAS with the configured voxel size and cubic interpolation. Categorical labels use nearest-neighbor interpolation. The target grid covers the voxel-edge extent, including oblique input orientations.
- Each full-volume channel is z-scored once after resampling using its population mean and standard deviation. Constant channels become zeros. Training transforms therefore use `normalize=False`.
- No registration, crop, skull stripping, mask-derived normalization, or persistent full-cohort cache is performed. A requested output is inverse-mapped to the original QSM grid before thresholding.

Spacing A is 0.5 mm in RAS X/Y/Z. Spacing B is 0.5/0.5/1.0 mm in RAS X/Y/Z. The research patch is 160 cubed, a multiple of 32. The synthetic profile uses a 16-cubed patch and does not use the real architecture.

## Regions, loss, and output labels

Raw categorical references accept only integer values 0, 1, and 2. Whole PRL target is `(label == 1) | (label == 2)`; core target is `label == 2`. The model emits two independent logits. The training loss is mean `BCEWithLogits` plus `1 - soft Dice` for each sample/region, with smooth `1e-5`.

At inference, each region probability is positive only when it is strictly greater than 0.5. The output starts as background, whole PRL is written as label 1, and core is written as label 2 afterward. This preserves the source nnU-Net overwrite order, including a predicted core voxel outside the predicted whole region. Such voxels are counted as hierarchy violations. Saved predictions are uint8 NIfTI-1 and are reloaded to check shape, affine, units, values, and finiteness.

Region metrics include TP/FP/FN, Dice, sensitivity, precision, and physical volumes. If both prediction and reference are empty, Dice is undefined (`null`); if only one side is empty, Dice is zero. Mean metrics omit undefined scores and report their counts.

## Reproducibility and output privacy

Each research run records the canonical config, relevant code/config source hash, installed package versions, upstream transform/scheduler commit identifiers, seed, fold number, manifest digest, split fingerprint, initialization mode, and authorized encoder checkpoint digest. It records counts instead of case identifiers in the run metadata printed by the trainer. The local per-case validation artifact is kept under ignored `.local` for OOF completeness checks. Ordinary CLI summaries redact identifiers and output paths.

The full training checkpoint stores model, optimizer, scheduler, epoch/update counters, best score, RNG states, and the same metadata. It loads on CPU with `weights_only=True`. Resume is permitted only from a checkpoint in the selected run directory whose metadata exactly matches the requested run.

## Current evidence and limits

The synthetic suite tests affine extent, oblique geometry, label alignment, normalization, label truth tables, loss gradients, empty metrics, sliding-window averaging, NIfTI write/reload, encoder stem adaptation with a local fixture, checkpoint resume state, metadata-only split validation, and OOF coverage. The tiny demo performs an optimizer update and synthetic inference.

Those checks do not prove the actual Asparagus model factory works in the current environment, that an authorized Faria checkpoint matches, that historical prepared labels equal the raw masks, or that any clinical metric reproduces. The separately invoked `model-self-check` exercises the actual architecture without pretrained weights if its pinned public dependencies install. Full research training, real cohort preprocessing, and held-out evaluation were not run.
