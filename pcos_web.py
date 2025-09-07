#!/usr/bin/env python3
"""
pcos_web.py
Single-file Flask app that:
 - Loads the trained model (pcos_output/best_model.pkl)
 - Provides an HTML UI for single-patient prediction
 - Accepts CSV upload for batch predictions and returns CSV with predictions

Run:
    source .venv/bin/activate
    python pcos_web.py
Then open http://127.0.0.1:5000 in your browser.
"""

import io
import json
import os
import re
import tempfile
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from flask import (Flask, Response, flash, redirect, render_template_string,
                   request, send_file, url_for)
from werkzeug.utils import secure_filename

# ---------- Config ----------
MODEL_PATH = Path("pcos_output/best_model.pkl")
ALLOWED_EXT = {"csv", "xlsx", "xls"}
UPLOAD_FOLDER = Path(tempfile.gettempdir()) / "pcos_uploads"
UPLOAD_FOLDER.mkdir(parents=True, exist_ok=True)

# canonical column names (what the model expects)
I_COL = "I beta-HCG(mIU/mL)"
II_COL = "II beta-HCG(mIU/mL)"
AMH_COL = "AMH(ng/mL)"

# ---------- Load model ----------
if not MODEL_PATH.exists():
    raise SystemExit(f"Model file not found at {MODEL_PATH}. Train the model first or place best_model.pkl there.")
model = joblib.load(MODEL_PATH)

# ---------- Helpers ----------
def normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Collapse unicode/multi spaces and strip headers."""
    newcols = []
    for c in df.columns:
        if not isinstance(c, str):
            c = str(c)
        c = re.sub(r'[\u00A0\u2000-\u200B]+', ' ', c)
        c = re.sub(r'\s+', ' ', c)
        c = c.strip()
        newcols.append(c)
    df = df.copy()
    df.columns = newcols
    return df

def try_map_columns(df: pd.DataFrame):
    """
    Try to map user columns to canonical I/II/AMH names.
    If exact canonical names present, use them. Otherwise find columns containing tokens.
    """
    df = normalize_columns(df)
    cols = list(df.columns)
    # exact present?
    if I_COL in cols and II_COL in cols and AMH_COL in cols:
        return df, I_COL, II_COL, AMH_COL
    # try find ones that contain tokens
    def find_like(tokens):
        for c in cols:
            low = c.lower()
            if all(t.lower() in low for t in tokens):
                return c
        return None
    i_found = find_like(["i", "beta", "hcg"])
    ii_found = find_like(["ii", "beta", "hcg"])
    amh_found = find_like(["amh"])
    # fallback: try 'beta' & 'hcg' and choose the first two matches as I/II
    if not (i_found and ii_found):
        matches = [c for c in cols if "beta" in c.lower() and "hcg" in c.lower()]
        if len(matches) >= 2:
            i_found, ii_found = matches[0], matches[1]
        elif len(matches) == 1:
            i_found = matches[0]
            # leave ii_found as None; we'll copy if missing
    if not amh_found:
        # try any column named 'amh' in any case
        for c in cols:
            if "amh" in c.lower():
                amh_found = c
                break
    return df, i_found, ii_found, amh_found

def coerce_and_fill(df, i_col, ii_col, amh_col):
    """Coerce numeric, apply Beta HCG rule, median impute remaining NaNs."""
    # convert to numbers
    for c in [i_col, ii_col, amh_col]:
        if c is None:
            continue
        df[c] = pd.to_numeric(df.get(c), errors="coerce")
    # Beta-HCG rule: if one missing, use the other
    if i_col and ii_col:
        mask_i_na = df[i_col].isna()
        if mask_i_na.any():
            df.loc[mask_i_na, i_col] = df.loc[mask_i_na, ii_col]
        mask_ii_na = df[ii_col].isna()
        if mask_ii_na.any():
            df.loc[mask_ii_na, ii_col] = df.loc[mask_ii_na, i_col]
    # impute remaining numeric columns with median (column-wise)
    for c in [i_col, ii_col, amh_col]:
        if c and df[c].isna().any():
            med = df[c].median()
            if pd.isna(med):
                med = 0.0
            df[c] = df[c].fillna(med)
    return df

def predict_dataframe(df):
    """Assumes df has canonical columns present -> returns preds and probs arrays"""
    X = df[[I_COL, II_COL, AMH_COL]].astype(float)
    preds = model.predict(X)
    probs = model.predict_proba(X)[:,1]
    return preds.astype(int), probs.astype(float)

# ---------- Flask app ----------
app = Flask(__name__)
app.secret_key = "replace-with-a-secure-random-key"  # NOT FOR PRODUCTION

# Simple HTML template with single form + CSV upload
HTML_TEMPLATE = """
<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <title>PCOS Predictor</title>
  <style>
    body { font-family: Arial, sans-serif; background:#fafafa; margin:40px; }
    .card { background:white; padding:20px; border-radius:8px; box-shadow:0 2px 6px rgba(0,0,0,0.08); max-width:900px; margin:auto; }
    input[type=text], input[type=number] { width:100%; padding:8px; margin:6px 0 12px 0; box-sizing:border-box; }
    label { font-weight:600; display:block; margin-top:8px; }
    .row { display:flex; gap:16px; }
    .col { flex:1; }
    .btn { background:#0b74de; color:white; padding:10px 16px; border:none; border-radius:6px; cursor:pointer; }
    .btn.secondary { background:#777; }
    table { width:100%; border-collapse:collapse; margin-top:12px;}
    th, td { padding:8px; border:1px solid #ddd; text-align:left; }
    .result { margin-top:12px; padding:12px; border-radius:6px; }
    .green { background:#e6fbe6; color:#0a8a0a; }
    .red { background:#ffecec; color:#b00; }
    .muted { color:#666; font-size:0.9em; }
    .small { font-size:0.9em; color:#444; margin-top:8px; }
  </style>
</head>
<body>
  <div class="card">
    <h2>PCOS Predictor</h2>
    <p class="muted">Enter lab values (units: mIU/mL for beta-HCG; ng/mL for AMH). Predictions from your trained model.</p>

    <form method="post" action="{{ url_for('single_predict') }}">
      <div class="row">
        <div class="col">
          <label for="i_val">I beta-HCG (mIU/mL)</label>
          <input name="i_val" id="i_val" type="number" step="any" required>
        </div>
        <div class="col">
          <label for="ii_val">II beta-HCG (mIU/mL)</label>
          <input name="ii_val" id="ii_val" type="number" step="any" required>
        </div>
        <div class="col">
          <label for="amh_val">AMH (ng/mL)</label>
          <input name="amh_val" id="amh_val" type="number" step="any" required>
        </div>
      </div>
      <div style="margin-top:12px;">
        <button class="btn" type="submit">Predict single patient</button>
        <a class="btn secondary" href="#batch" style="text-decoration:none; margin-left:8px;">Go to batch</a>
      </div>
    </form>

    {% if single_result %}
      <div class="result {{ 'green' if single_result.pred==1 else 'red' }}">
        <strong>Prediction:</strong> {{ single_result.pred }} &nbsp; (1 = PCOS, 0 = No PCOS)
        <div class="small"><strong>Probability of PCOS:</strong> {{ '%.3f'|format(single_result.prob) }}</div>
      </div>
    {% endif %}

    <hr>

    <h3 id="batch">Batch CSV upload</h3>
    <p class="muted">Upload CSV/Excel. Columns should be named (or similar to): <code>I beta-HCG(mIU/mL)</code>, <code>II beta-HCG(mIU/mL)</code>, <code>AMH(ng/mL)</code>. If a column is missing, the app will try to find one similar. Rows with missing values will be median-imputed.</p>

    <form method="post" action="{{ url_for('batch_predict') }}" enctype="multipart/form-data">
      <input type="file" name="file" accept=".csv,.xlsx,.xls" required>
      <div style="margin-top:8px;">
        <button class="btn" type="submit">Upload & Predict</button>
      </div>
    </form>

    {% if batch_info %}
      <h4 style="margin-top:16px;">Batch results</h4>
      <p class="small">Processed file: <code>{{ batch_info.out_name }}</code> — <a href="{{ url_for('download_file', filename=batch_info.out_name) }}">download</a></p>
      <table>
        <thead><tr><th>Metric</th><th>Value</th></tr></thead>
        <tbody>
          <tr><td>Rows processed</td><td>{{ batch_info.rows }}</td></tr>
          <tr><td>Columns detected</td><td>{{ batch_info.cols }}</td></tr>
        </tbody>
      </table>
    {% endif %}

    <hr>
    <p class="muted">App runtime: {{ timestamp }}</p>
  </div>
</body>
</html>
"""

# ---------- Routes ----------
@app.route("/", methods=["GET"])
def index():
    return render_template_string(HTML_TEMPLATE, single_result=None, batch_info=None, timestamp=datetime.now().isoformat())

@app.route("/single_predict", methods=["POST"])
def single_predict():
    try:
        i_val = float(request.form.get("i_val"))
        ii_val = float(request.form.get("ii_val"))
        amh_val = float(request.form.get("amh_val"))
    except Exception as e:
        flash("Invalid numeric input.")
        return redirect(url_for("index"))

    # prepare DataFrame with canonical columns
    df = pd.DataFrame([{I_COL: i_val, II_COL: ii_val, AMH_COL: amh_val}])
    # model expects same ordering
    preds, probs = predict_dataframe(df)
    result = {"pred": int(preds[0]), "prob": float(probs[0])}
    return render_template_string(HTML_TEMPLATE, single_result=result, batch_info=None, timestamp=datetime.now().isoformat())

@app.route("/batch_predict", methods=["POST"])
def batch_predict():
    f = request.files.get("file")
    if not f:
        flash("No file uploaded.")
        return redirect(url_for("index"))

    filename = secure_filename(f.filename)
    ext = filename.rsplit(".", 1)[-1].lower() if "." in filename else ""
    if ext not in ALLOWED_EXT:
        flash("Unsupported file type. Upload CSV or Excel.")
        return redirect(url_for("index"))

    # read uploaded file into DataFrame
    try:
        if ext == "csv":
            s = f.stream.read()
            df = pd.read_csv(io.BytesIO(s))
        else:
            # excel
            s = f.read()
            df = pd.read_excel(io.BytesIO(s), engine="openpyxl")
    except Exception as e:
        flash(f"Could not read uploaded file: {e}")
        return redirect(url_for("index"))

    # Attempt to map columns to canonical names
    df_norm, i_found, ii_found, amh_found = try_map_columns(df)

    # If mapping failed to find any required columns, notify but proceed if at least AMH+one HCG exists
    if not (i_found or ii_found or amh_found):
        flash("Could not find I/II beta-HCG and AMH columns in the uploaded file.")
        return redirect(url_for("index"))

    # Create a local copy with canonical column names if found
    df_work = df_norm.copy()
    # rename found columns to canonical names when found
    mapping = {}
    if i_found:
        mapping[i_found] = I_COL
    if ii_found:
        mapping[ii_found] = II_COL
    if amh_found:
        mapping[amh_found] = AMH_COL
    df_work = df_work.rename(columns=mapping)

    # Coerce numerics, apply beta-hcg fill rule, impute medians
    df_work = coerce_and_fill(df_work, I_COL if I_COL in df_work.columns else None,
                              II_COL if II_COL in df_work.columns else None,
                              AMH_COL if AMH_COL in df_work.columns else None)

    # Ensure canonical columns exist now
    # If any canonical missing, add column with zeros (so model can accept)
    for c in [I_COL, II_COL, AMH_COL]:
        if c not in df_work.columns:
            df_work[c] = 0.0

    # Make predictions
    preds, probs = predict_dataframe(df_work)

    df_out = df.copy()  # original structure kept
    df_out["PCOS_Pred"] = preds
    df_out["PCOS_Prob"] = probs

    # write to temporary file for download
    out_name = f"pcos_predictions_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
    out_path = UPLOAD_FOLDER / out_name
    df_out.to_csv(out_path, index=False)

    batch_info = {"out_name": out_name, "rows": len(df_out), "cols": list(df_out.columns)[:8]}
    return render_template_string(HTML_TEMPLATE, single_result=None, batch_info=batch_info, timestamp=datetime.now().isoformat())

@app.route("/download/<path:filename>", methods=["GET"])
def download_file(filename):
    p = UPLOAD_FOLDER / filename
    if not p.exists():
        return "File not found", 404
    return send_file(str(p), as_attachment=True)

# ---------- Run ----------
if __name__ == "__main__":
    # dev server
    app.run(debug=True, host="127.0.0.1", port=5000)
