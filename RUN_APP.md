# Web App Setup & Run Instructions

This web application wraps the repository's existing pre-trained TensorFlow/Keras CNN (`model/`) in a FastAPI backend (`app/main.py`) and a responsive frontend (`app/static/`).

## Verified Model & Preprocessing Details

- **Model**: Loaded once at startup from `model/` (original repository SavedModel; overrideable via `CURRENCY_MODEL_DIR` if needed, e.g. `my_model`).
- **Class Mapping** (verified from `Currency_Classification.ipynb` Cells 6 and 29):
  - `0 -> ₹10` (`10`)
  - `1 -> ₹20` (`20`)
  - `2 -> ₹50` (`50`)
  - `3 -> ₹100` (`100`)
  - `4 -> ₹200` (`200`)
  - `5 -> ₹500` (`500`)
  - `6 -> ₹2000` (`2000`)
- **Preprocessing**: RGB decoding, Keras `smart_resize` to `(128, 128)` with `interpolation="bicubic"` (`crop_to_aspect_ratio=True`), normalized by `image / 255.0` as `float32`.
- **Privacy**: Uploaded images are processed strictly in memory and are never saved to disk.
- **Experimental Disclaimer**: This is an experimental classifier trained on the project's dataset (`README.md` reports `99.60%` validation accuracy; verified evaluation of `model/` on the notebook's 247-image validation split is `98.79%`). It does **not** detect counterfeit notes or guarantee real-world predictions.

## Prerequisites

Use Python 3.11 with TensorFlow 2.15 (which matches the saved model format in `model/`).

```powershell
python -m pip install -r requirements.txt
```

## Run the Server

From the repository root (`Indian-Currency-Classification`):

```powershell
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Then open [http://127.0.0.1:8000](http://127.0.0.1:8000) in your browser.

## Run Automated Tests

```powershell
python -m unittest discover -s tests -v
```
