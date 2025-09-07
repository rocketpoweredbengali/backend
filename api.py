#!/usr/bin/env python3
"""
api.py
A Flask-based API for the PCOS prediction model.
- Provides a `/predict/single` endpoint for individual predictions.
- Provides a `/predict/batch` endpoint for CSV/Excel file uploads.
- Includes robust data cleaning and imputation logic from the training script.

To run:
1. Make sure 'best_model.pkl' is in the 'pcos_output' folder.
2. Run the server: `python api.py`
The API will be available at http://127.0.0.1:5000
"""
import io
import os
import re

import joblib
import pandas as pd
from flask import Flask, jsonify, request
from flask_cors import CORS

# ---------- Configuration & Model Loading ----------

# Use canonical column names as defined in your training script
I_COL = "I beta-HCG(mIU/mL)"
II_COL = "II beta-HCG(mIU/mL)"
AMH_COL = "AMH(ng/mL)"
MODEL_FEATURES = [I_COL, II_COL, AMH_COL]

# --- Load the Model ---
MODEL_PATH = os.path.join("pcos_output", "best_model.pkl")

if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(f"Model file not found at '{MODEL_PATH}'. Please train the model first.")

try:
    model = joblib.load(MODEL_PATH)
    print("✅ Model loaded successfully.")
except Exception as e:
    print(f"❌ Error loading model: {e}")
    model = None

# --- Initialize Flask App ---
app = Flask(__name__)
# Allow requests from your Next.js app (which runs on a different port)
CORS(app)

# ---------- Data Processing Helpers (from your scripts) ----------

def normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Cleans column headers."""
    new_cols = []
    for c in df.columns:
        c = str(c)
        c = re.sub(r'[\u00A0\u2000-\u200B]+', ' ', c)
        c = re.sub(r'\s+', ' ', c).strip()
        new_cols.append(c)
    df = df.copy()
    df.columns = new_cols
    return df

def try_map_columns(df: pd.DataFrame) -> dict:
    """Tries to find the required columns and returns a mapping to canonical names."""
    df_norm = normalize_columns(df)
    cols = list(df_norm.columns)
    mapping = {}

    def find_like(tokens):
        for col in cols:
            if all(token.lower() in col.lower() for token in tokens):
                return col
        return None

    i_found = find_like(["i", "beta", "hcg"])
    ii_found = find_like(["ii", "beta", "hcg"])
    amh_found = find_like(["amh"])

    if i_found: mapping[i_found] = I_COL
    if ii_found: mapping[ii_found] = II_COL
    if amh_found: mapping[amh_found] = AMH_COL
    
    return mapping

def process_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Applies the full cleaning, imputation, and preparation pipeline."""
    # Find and rename columns
    mapping = try_map_columns(df)
    if not mapping:
        raise ValueError("Could not find required columns (I/II beta-HCG, AMH) in the data.")
    
    df_processed = df.rename(columns=mapping)

    # Coerce to numeric, applying NaN where conversion fails
    for col in MODEL_FEATURES:
        if col in df_processed.columns:
            df_processed[col] = pd.to_numeric(df_processed[col], errors='coerce')

    # Fill any canonical columns that are entirely missing after rename
    for col in MODEL_FEATURES:
        if col not in df_processed.columns:
            df_processed[col] = 0.0 # Or np.nan, to be imputed

    # Beta-HCG rule: if one is missing, fill with the other
    if I_COL in df_processed.columns and II_COL in df_processed.columns:
        i_na = df_processed[I_COL].isna()
        ii_na = df_processed[II_COL].isna()
        df_processed.loc[i_na, I_COL] = df_processed.loc[i_na, II_COL]
        df_processed.loc[ii_na, II_COL] = df_processed.loc[ii_na, I_COL]

    # Impute remaining NaNs with column median
    for col in MODEL_FEATURES:
        if df_processed[col].isna().any():
            median_val = df_processed[col].median()
            df_processed[col] = df_processed[col].fillna(median_val)
            
    return df_processed

# ---------- API Endpoints ----------

@app.route("/predict/single", methods=["POST"])
def single_predict():
    """Endpoint for single patient prediction."""
    if model is None:
        return jsonify({"error": "Model is not loaded"}), 500

    try:
        data = request.get_json()
        # Create a DataFrame from the incoming JSON
        df = pd.DataFrame([data])
        
        # Process the single row
        df_processed = process_dataframe(df)

        # Predict
        X = df_processed[MODEL_FEATURES]
        prediction = model.predict(X)[0]
        probability = model.predict_proba(X)[0][1]

        return jsonify({
            "prediction": int(prediction),
            "probability": float(probability)
        })

    except Exception as e:
        return jsonify({"error": str(e)}), 400

@app.route("/predict/batch", methods=["POST"])
def batch_predict():
    """Endpoint for batch prediction from a file upload."""
    if model is None:
        return jsonify({"error": "Model is not loaded"}), 500

    if 'file' not in request.files:
        return jsonify({"error": "No file part in the request"}), 400

    file = request.files['file']
    if file.filename == '':
        return jsonify({"error": "No file selected"}), 400

    try:
        # Read file into pandas DataFrame
        if file.filename.endswith('.csv'):
            df = pd.read_csv(file.stream)
        elif file.filename.endswith(('.xls', '.xlsx')):
            df = pd.read_excel(file.stream)
        else:
            return jsonify({"error": "Unsupported file type. Please use CSV or Excel."}), 400

        # Process the entire dataframe
        df_processed = process_dataframe(df.copy())

        # Predict on the processed data
        X = df_processed[MODEL_FEATURES]
        predictions = model.predict(X)
        probabilities = model.predict_proba(X)[:, 1]

        # Add predictions back to the original dataframe
        df_out = df.copy()
        df_out['PCOS_Prediction'] = predictions.astype(int)
        df_out['PCOS_Probability'] = probabilities.astype(float)
        
        # Convert result to JSON and send back
        result_json = df_out.to_json(orient="records")
        return result_json

    except Exception as e:
        return jsonify({"error": str(e)}), 400

# ---------- Run Server ----------
if __name__ == "__main__":
    print("Starting Python Flask server for PCOS prediction...")
    app.run(port=5000, debug=True)