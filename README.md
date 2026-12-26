# Facial Recognition Project

Facial Recognition Project is a PyTorch face-embedding application trained with triplet loss on Labeled Faces in the Wild (LFW). It includes identity-wise training and validation, independent DevTest verification, a FastAPI image/video/webcam backend, and a browser UI for recognition and enrollment.

## Project layout

```text
data/lfw/
├── lfw-deepfunneled/<identity>/<identity>_<number>.jpg
└── splits/                   # Official LFW CSVs plus generated train/validation CSVs
notebooks/
src/
├── model.py
├── loss.py
├── dataset.py
├── mining.py
├── preprocessing.py
├── train.py
├── test.py
├── evaluation.py
├── app.py
└── backend/
models/
results/
├── plots/
└── videos/
gallery/                       # Local enrolled gallery; excluded from Git
frontend/
tests/
```

The LFW image directory, model weights, YuNet detector, and enrolled gallery are local runtime data and are intentionally excluded from Git. The gallery is stored as a metadata JSON and an NPZ embedding array; keep both files together.
The previously requested `docs/self_evaluation_form.pdf` was not present in the repository; no replacement was fabricated.

## Environment

Python 3.13 and the versions in `requirements.txt` are used by this project.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Prepare LFW

Place the official `lfw-deepfunneled` identity folders at `data/lfw/lfw-deepfunneled/` and LFW metadata/verification CSVs in `data/lfw/splits/`. Required source metadata includes `lfw_allnames.csv`, `peopleDevTrain.csv`, `peopleDevTest.csv`, `matchpairsDevTest.csv`, and `mismatchpairsDevTest.csv`.

```powershell
python -m src.preprocessing
```

This validates the identity metadata and image files, makes deterministic identity-disjoint `peopleTrain.csv` and `peopleValidation.csv` from `peopleDevTrain.csv`, leaves `peopleDevTest.csv` independent, and generates image-count and pixel-dimension plots from the actual local data.

## Train and evaluate

```powershell
python -m src.train --epochs 20 --mining-strategy semi-hard
python -m src.evaluation
```

Training forms batches from multiple identities, supports easy, semi-hard, and hard online mining, and selects the best checkpoint using validation ROC-AUC. The recognition threshold is selected on the identity-wise validation pairs using balanced accuracy; the independent DevTest set is not used for threshold selection. Training saves:

- `models/best_model.pth` and `models/config.json`
- `results/plots/training_loss.png`

Independent evaluation reports accuracy, balanced accuracy, precision, recall, F1, ROC-AUC, false-accept/false-reject rates, equal-error rate, and the number of predictions classified as `Unknown`. It writes `results/part_c_metrics.json` and genuine ROC, confusion-matrix, distance-histogram, and PCA embedding plots under `results/plots/`.

`--steps-per-epoch` bounds CPU training time (default: 100 identity batches); pass `--steps-per-epoch 0` for a full pass over the training images each epoch. Training is reproducible with `--seed`.

## Run the application

The API requires the trained checkpoint/configuration and starts with:

```powershell
uvicorn src.app:app --reload
```

Open `frontend/index.html` while the API is running at `http://127.0.0.1:8000`. The UI supports image recognition, video processing (FFmpeg with `libx264` required for MP4 output), webcam streaming, enrollment from uploaded images or camera captures, and gallery management. The enrollment guidance shows the actual configured Euclidean-distance threshold; matches at or below it are recognized, and other faces are labeled `Unknown`.

Displayed match/unknown scores are distance-derived indicators, not calibrated probabilities.

## Tests

```powershell
python -m unittest discover -s tests -v
```
