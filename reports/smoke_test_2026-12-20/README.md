# NT-v2 checkpoint smoke test — 20 December 2026

This run exercised the training, validation, checkpoint saving, and checkpoint
loading pipeline on small subsets. The validation metrics describe this short
sanity check; they are insufficient to assess full-dataset model performance.

## Setup

- Run ID: `ntv2_head_20261220_111059_793215`.
- Model: `InstaDeepAI/nucleotide-transformer-v2-250m-multi-species`.
- Dataset: `InstaDeepAI/nucleotide_transformer_downstream_tasks_revised`,
  task `splice_sites_acceptors`.
- Split: chromosome 19 held out from the supplied training split for validation.
- Training: frozen pretrained backbone with a trainable classification head.
- Available training subset: first 32 rows of the training split after holding
  out chromosome 19; shuffled in the training DataLoader.
- Training performed: 5 batches of 4, processing 20 examples.
- Validation subset: first 16 chromosome-19 examples; batch size 4.
- Optimizer: Adam, fixed learning rate `0.003`.
- Execution: CPU, float32, PyTorch `2.13.0`.

## Validation and checkpoint reload

| Metric | Saved result | After checkpoint reload |
| --- | ---: | ---: |
| Validation loss | 0.9204977452754974 | 0.9204977452754974 |
| Validation accuracy | 0.1875 (18.75%, 3/16) | 0.1875 (18.75%, 3/16) |
| Validation examples | 16 | 16 |

Reloading `best.pt` and evaluating the same validation subset reproduced the
saved aggregate results exactly. The absolute loss difference was `0.0`.
The comparison allows a small floating-point tolerance for loss and requires
exact agreement for accuracy and example count.

There was one validation pass, so the best and last checkpoints represent the
same training step. Individual predictions were not saved during the original
run; the reload check compares aggregate loss, accuracy, and example count.

## Files

- `config.json`: original recorded run configuration, including backbone revision.
- `history.csv`: original validation history from the run.
- `checkpoint_reload_check.json`: reload comparison, with local absolute paths
  replaced by portable descriptions; validation sequence identifiers retained.

The checkpoint weight files are stored separately and are not included in this
report. Their original local run directory is
`results/ntv2_head_20261220_111059_793215/`.

## Reproducibility notes

This experiment used the local work-in-progress implementation. An exact source
code snapshot, dataset revision, and random seed were not recorded with the run.
The saved backbone revision, configuration, and validation row identifiers
document part of the setup; they do not guarantee identical results from a new
training run. The successful reload check concerns the existing saved model.
