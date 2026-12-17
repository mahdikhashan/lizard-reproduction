Lizard Reproduction
---

Turns Llama-3.2-1B into a [Lizard](https://arxiv.org/abs/2507.09025) model: gated linear attention plus a sliding-window softmax attention with sink tokens and RoPE. Training is a two-stage distillation from the original model, in bfloat16.

### Setup

```bash
make env
conda activate distill_lizard_llama_3_2_1B
```

- log in to Hugging Face (`hf auth login`), Llama-3.2-1B is gated.
- log in to wandb (`wandb login`), or set `WANDB_MODE=disabled`.

### Usage

```bash
make test           # tests on CPU
make train          # stage 1 and stage 2, needs a GPU
make train-kernel   # the same training with the Triton kernels
make evaluate       # Table 9 of the paper for the trained model
make evaluate-llama # the same for the original model
```

- every command uses `configs/lizard-1b.yaml`. Use another one with `CONFIG=configs/<name>.yaml`.
- run only one stage with `STAGE=stage1` or `STAGE=stage2 STAGE1_CKPT=<checkpoint>`.
- `configs/lizard-1b-mse1000-triton-fp32lizard.yaml` keeps the Lizard parameters in float32, so the window weight α can move away from 1.0. The rest of the model stays in bfloat16.
- checkpoints are saved to `checkpoints/` and uploaded to the Hugging Face repo in the config.

#### Layout

- `configs/`: one YAML file for each experiment
- `src/lizard_attention.py`: the Lizard attention layer
- `src/kernels/`: Triton kernels of the two branches
- `src/train.py`, `src/evaluate.py`: training and evaluation
- `src/benchmark.py`, `src/xai.py`: kernel benchmark and figures of the thesis
- `tests/`: tests against slow reference versions of each formula
