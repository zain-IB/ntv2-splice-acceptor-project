# NT-v2 splice-acceptor classification

A learning project implementing a genomic sequence classification pipeline with
Hugging Face and PyTorch. The focus is understanding and writing the data,
model, training, and validation code directly.

## Model and dataset

- Model: `InstaDeepAI/nucleotide-transformer-v2-250m-multi-species`.
- Dataset: `InstaDeepAI/nucleotide_transformer_downstream_tasks_revised`,
  `splice_sites_acceptors` task.
- Validation: chromosome 19 is held out from the provided training split.
- Current training approach: freeze the pretrained backbone and train a
  two-class classification head.

## Current implementation

| File | Purpose |
| --- | --- |
| `scripts/audit_dataset.py` | Load data, inspect sequence motifs and chromosomes, and define data splits. |
| `src/data.py` | Custom PyTorch dataset and tokenization/padding collator. |
| `src/model.py` | NT-v2 classifier using attention-mask mean pooling, dropout, and a linear head. |
| `scripts/investigate_model.py` | Explore tokenization, parameters, and model outputs. |
| `scripts/test_data_pipeline.py` | Explore and check the data-to-model pipeline. |
| `scripts/train.py` | Prototype training and validation loops, with mixed-precision training code. |

## Status

Work in progress. This snapshot preserves the implementation at its current
learning milestone; it is not a validated training release. In particular,
the training script still needs its undefined `g` variable and outer-loop
stopping condition corrected. Learning-rate schedulers are defined but are
not yet stepped in the training loop. Dependency versions and reproducible
setup instructions remain to be documented; `requirements.txt` is currently
empty.

The code uses PyTorch, Transformers, Datasets, NumPy, and Matplotlib.
Some modules load models or datasets when imported, so importing them may
trigger downloads. Training has not been run as part of preparing this upload.

Local environments, generated results, caches, model weights, and credentials
are not intended to be versioned here. Models and datasets are obtained from
their upstream Hugging Face repositories.
