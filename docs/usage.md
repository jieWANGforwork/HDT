# Training and evaluation

Follow the [installation instructions](../README.md) and prepare the
[session data](data.md). Run the commands from the repository root.

## Training

```bash
export CONFIG=configs/experiments/reddit_main.yaml
bash scripts/train.sh
```

To use another dataset or the inter-session ablation, choose the matching
[YAML file](../configs/experiments) before training.

## Evaluation and inference

Use the same configuration and specify a checkpoint from
`training.checkpoint_dir`.

```bash
export CHECKPOINT=/path/to/checkpoint.pt
bash scripts/eval.sh
INPUT="1,2,3,4" TOP_K=10 bash scripts/infer.sh
```

The item IDs in `INPUT` must use the dataset's item mapping.
