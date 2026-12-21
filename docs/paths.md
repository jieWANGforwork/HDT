# Project paths

| Directory | Contents |
| --- | --- |
| `configs/experiments/` | Dataset settings and model variants |
| `data/raw/` | Source interaction logs |
| `data/interim/` | Intermediate files produced during preprocessing |
| `data/external/` | External input files |
| `data/processed/` | [Item tables and session replay buffers](../data/README.md) |
| `checkpoints/<dataset>/` | Trained models, configured by `training.checkpoint_dir` |
| `outputs/<dataset>/` | Predictions and evaluation outputs |
| `logs/` | Training, evaluation and inference logs |
| `runs/<dataset>/` | Per-run outputs |
| `reports/` | Metrics, figures and tables |

Dataset directories use the names `reddit`, `xing`, `lfm` and `lfmalbum`.
