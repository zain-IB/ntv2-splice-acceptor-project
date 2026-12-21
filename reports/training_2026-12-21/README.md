# NT-v2 head training: 10,000 batches

The resumed run completed on 21 December 2026 and saved both its best and final
classification-head checkpoints. The best saved validation loss occurred at
step 7,271; continuing to step 10,000 did not improve it.

| Saved checkpoint | Processed training batches | Validation loss | Validation accuracy | Validation examples |
| --- | ---: | ---: | ---: | ---: |
| `best.pt` | 7,271 | 0.444100 | 79.08% | 918 |
| `last.pt` | 10,000 | 0.463884 | 78.43% | 918 |

These are chromosome-19 validation results, not held-out test results. Accuracy
is stored as a fraction in the CSV and JSON files. Selection uses the lowest
validation loss. There are two recorded validation evaluations, so the report
does not establish a detailed learning curve or explain the small change in
performance.

## Experiment setup

- Model: `InstaDeepAI/nucleotide-transformer-v2-250m-multi-species` (250M).
- Backbone revision: `c0f0359229f36ff6bc3a021247eefe0a9c344bd1`.
- Dataset: `InstaDeepAI/nucleotide_transformer_downstream_tasks_revised`,
  task `splice_sites_acceptors`.
- Training split: 29,082 examples after excluding chromosome 19 from the supplied
  training split; validation: 918 chromosome-19 examples.
- Frozen pretrained backbone; attention-mask mean pooling, dropout 0.1, and a
  trainable linear classification head with two outputs.
- Optimizer: Adam, fixed learning rate 0.003; no learning-rate scheduler.
- Batch size: 4 for training and validation.
- Device and precision: Apple GPU through MPS, float32, no AMP; recorded PyTorch
  version 2.13.0.
- Budget: 10,000 processed training batches in total. With 7,271 batches in a
  full training pass, this is approximately 1.38 passes, not five epochs.

## Recovery and interpretation

The first attempt reached 10,000 batches but failed to save its final checkpoint
when local storage was almost full. The valid checkpoint at step 7,271 retained
the trained head and Adam state. The recovery restored that state and processed
2,729 additional training batches in a new run directory:

`results/ntv2_head_resumed_20261221_131604_798459/`

The original random-number-generator and shuffle states were not saved, so the
continuation was not an exact replay of the interrupted attempt. Its previously
unsaved final model is not represented by these checkpoints. `best.pt` retains
the recovered step-7,271 model; `last.pt` contains the resumed step-10,000 model.
The first history row was inherited from the original run, and the second was
recorded during recovery.

## Files

- `config.json`: recorded resumed-run configuration with a portable source path.
- `history.csv`: both recorded validation evaluations, with full-precision values.
- `last_validation_metrics.json`: final validation evaluation.
- `validation_summary.json`: best/final checkpoint comparison.
- `best.pt`, `last.pt`: compact checkpoints, approximately 23 KB each.
- `export_verification.json`: export checks and hashes of current source files.

The compact checkpoints contain `head_state_dict`, Adam optimizer state, training
progress, validation metrics, history, and configuration. They do not include the
frozen backbone. Reconstruct that backbone from the model ID and exact revision
above, then load `checkpoint["head_state_dict"]` into
`model.classifier.load_state_dict(...)`. They are not Hugging Face
`save_pretrained` directories and do not use the older full `model_state_dict`
format.

`scripts/resume_head_training.py` supports this compact format. It expects the
specified backbone and tokenizer revision to be present in the local Hugging Face
cache (`local_files_only=True`). The original `scripts/train.py` still writes
full backbone-plus-head checkpoints, which are much larger. Only compact
checkpoints are included in this report.

## Verification and reproducibility

Both exported checkpoints loaded successfully on CPU with `weights_only=True`.
Their head tensors and optimizer states were compared with the source files and
matched exactly. Their stored validation metrics match the CSV history. Local
absolute paths were converted to repository-relative paths in exported metadata;
the original run files were not modified.

Validation inference was not repeated as part of preparing this report. An exact
initial source snapshot, dataset revision, and original random seed were not
recorded with the run. The source hashes identify code present at export time,
not proof of the exact initial training source. The pinned backbone revision and
saved state support reuse of the existing model, but do not guarantee identical
results from retraining.
