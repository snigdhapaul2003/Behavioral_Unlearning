# Behavioral Unlearning

This repository contains code for reducing the use of retracted or unsupported scientific claims in generated summaries.

The project includes:

- `Benchmark_design/`: scripts for building the scientific summarization benchmark.
- `Sci_GRPO/`: GRPO training code and the claim-aware reward model.

## Setup

```bash
pip install -r Sci_GRPO/requirements.txt
```

## Training

```bash
python Sci_GRPO/train_grpo.py
```

Large datasets and model checkpoints are not included in this repository.
