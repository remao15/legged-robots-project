# Flat locomotion and stairs experiments

This branch contains our current work on:
- `notebooks/01_flat_terrain.ipynb`: flat terrain baseline.
- `notebooks/02_flat_analysis.ipynb`: training curves and locomotion analysis.
- `src/lr_project/metrics.py`: locomotion metrics.
- `notebooks/03_stairs.ipynb`: stairs experiments.

## Stairs variants

| Variant | Description |
|---|---|
| baseline | Original stairs reward configuration |
| yaw_tracking | Angular velocity tracking weight increased to 1.0 |
| heading_v3 | Added heading observation and alignment penalty |
| flat_transfer_v4 | Initialized from Flat weights |
| progress_heading_v5 | Fine-tuned V3 with forward progress reward and tighter velocity tracking |

## Important notes

- The notebooks contain experimental code and are still being refined.
- Training logs and checkpoints are excluded by `.gitignore`.
- To reproduce training, follow the setup instructions in the main README and run the required training cells.
- V4 requires a Flat baseline checkpoint.
- V5 requires a V3 checkpoint.
- To evaluate our trained policies without retraining, the corresponding checkpoints must be shared separately.
- Our current visual assessment of V5: climbs stairs and advances well, but heading control and gait coordination still need improvement.
