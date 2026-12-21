# NT-v2 splice-acceptor classification

A learning project implementing a genomic sequence classification pipeline with
PyTorch and Hugging Face: dataset auditing, tokenization, classification,
validation, and checkpoint recovery.

## Experiment

The model is `InstaDeepAI/nucleotide-transformer-v2-250m-multi-species`, with a
frozen pretrained backbone, masked mean pooling, dropout, and a trainable
two-class linear head. Training uses Adam with a fixed learning rate of `0.003`
and no learning-rate scheduler.

The `splice_sites_acceptors` task comes from
`InstaDeepAI/nucleotide_transformer_downstream_tasks_revised`. Chromosome 19 is
held out from the provided training split: **29,082 training examples** and
**918 validation examples**.

## Recorded training result

The run used the Apple GPU through MPS, float32 without AMP, and batch size 4.
After a checkpoint write failed, training resumed from the saved state at step
7,271 and continued to a total step count of 10,000.

| Saved checkpoint | Step | Validation accuracy | Validation loss |
| --- | ---: | ---: | ---: |
| Best, selected by lowest validation loss | 7,271 | 79.08% | 0.444100 |
| Final resumed state | 10,000 | 78.43% | 0.463884 |

See the [training report](reports/training_2026-12-21/README.md) for the recorded
configuration, metrics, and compact head checkpoints. The earlier
[smoke-test report](reports/smoke_test_2026-12-20/README.md) documents the initial
pipeline and checkpoint-loading check.

## Code and checkpoints

| File | Purpose |
| --- | --- |
| `scripts/audit_dataset.py` | Dataset inspection, motif analysis, and chromosome-based splits. |
| `src/data.py` | Dataset wrapper and tokenizer collator. |
| `src/model.py` | Frozen-backbone classifier architecture. |
| `scripts/train.py` | Fresh training, validation, and full-model checkpoint saving. |
| `scripts/resume_head_training.py` | Resume training with compact head and optimizer checkpoints, retaining the pretrained backbone revision. |
| `scripts/investigate_model.py` | Exploratory tokenizer and model inspection. |

Local `results/`, environments, and caches are ignored. Curated reports contain
small metrics files and compact head checkpoints; full backbone checkpoints
are kept locally.

## Reproducibility status

This remains a work in progress. Dependencies include PyTorch, Transformers,
Datasets, NumPy, and Matplotlib; `requirements.txt` is currently empty and
versions are not pinned. Original RNG and data-shuffling state were not saved,
so resumed training is not an exact replay. The accompanying source is a
current snapshot; the exact source revision used for the original run was
not recorded.
