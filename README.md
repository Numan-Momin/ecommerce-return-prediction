# E-Commerce Return Prediction

This is a small Streamlit app and backend that generates a synthetic e-commerce dataset, trains an XGBoost model to predict returns, and provides a UI for analysis.

Quick start (Windows PowerShell)

1. Open a terminal in the project folder:

```powershell
cd "C:\Users\momin\OneDrive\Desktop\ecommerce-return-prediction"
```

2. Run the single helper script (recommended):

```powershell
.\run_project.ps1
```

This will create a `venv` (if missing), install packages from `requirements.txt`, and start the Streamlit app. When Streamlit starts it will print the Local URL (http://localhost:8501 or similar) — open that in your browser.

Alternative manual commands

```powershell
# create venv
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
python -m streamlit run app.py
```

Backend (train without UI)

```powershell
python backend.py --no-interactive
```

Contents

- `app.py` — Streamlit UI
- `backend.py` — dataset generation and training utilities
- `requirements.txt` — Python dependencies
- `run_project.ps1` — helper to create venv and start the app

Notes

- Do not run `python app.py` directly — run it via `streamlit run app.py` (the helper script does this).
- If you need me to prepare a short demo script or package the app for submission (zip), tell me and I will do it for you.
