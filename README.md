# skin-lesion-classification
Final Project for MATH 540: Mathematical Data Science

Skin lesion classification on HAM10000, comparing a base CNN trained from scratch with DenseNet201 transfer learning.
This README will be updated as we progress through the project.

## Layout

| Path | Purpose |
| --- | --- |
| `01_exploration_preprocessing.ipynb` | Data exploration, lesion-level train/valid/test split, saves `splits/*.csv` |
| `02_base_cnn.ipynb` | Base CNN training + evaluation |
| `03_densenet201.ipynb` | DenseNet201 transfer learning + evaluation |
| `04_comparison.ipynb` | Side-by-side comparison from saved results |
| `src/config.py` | Seed, device, label map, preprocessing constants, paths |
| `src/data.py` | `HAM10000` Dataset, transforms, `load_splits()`, DataLoaders |
| `src/models.py` | Base CNN and DenseNet201 definitions |
| `src/engine.py` | Shared training / evaluation loops |
| `src/metrics.py` | Shared metric summaries and plots |
| `splits/` | Saved split CSVs (committed so every notebook uses the same split) |
| `results/<model>/` | Metrics and predictions per model (checkpoints gitignored) |

Run notebook 01 first to create the splits. Run notebooks from the repo root so `src` is importable; on Colab, the first cell clones the repo.
