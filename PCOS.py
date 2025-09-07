#!/usr/bin/env python3
"""
PCOS_opt_full.py
Robust ML pipeline for PCOS prediction from clinical CSV/XLSX.
- Auto-detect & normalize messy headers (multiple spaces, unicode spaces)
- Flexible column lookup for I/II beta-HCG and AMH
- Fill Beta-HCG Case I/II per rule: if one missing, copy the other
- Impute remaining numeric NaNs (median)
- Flags manipulated rows for Excel highlighting
- Trains Logistic Regression and GridSearch-tuned RandomForest
- Saves best model, metrics JSON, cleaned Excel with conditional formatting

Usage:
    python PCOS_opt_full.py --input PCOS_infertility.csv
"""

import argparse
import json
import logging
import re
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

# ---------- Config ----------
DEFAULT_INPUTS = ["PCOS_infertility.csv", "PCOS_data_without_infertility.xlsx"]
OUT_DIR = Path("pcos_output")
OUT_DIR.mkdir(parents=True, exist_ok=True)
MODEL_OUT = OUT_DIR / "best_model.pkl"
CLEANED_OUT_XLSX = OUT_DIR / "pcos_cleaned_with_flags.xlsx"
METRICS_JSON = OUT_DIR / "metrics_summary.json"

# Canonical column title we'll map to after discovery (for readability in logs)
CANON_PCOS = "PCOS (Y/N)"
CANON_I = "I beta-HCG(mIU/mL)"
CANON_II = "II beta-HCG(mIU/mL)"
CANON_AMH = "AMH(ng/mL)"
ID_COLS_PREFERRED = ["Sl. No", "Patient File No.", "Patient File No", "Sl. No."]

# ---------- Logging ----------
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")


# ---------- Utility functions ----------
def find_input(provided: str = None) -> Path:
    if provided:
        p = Path(provided)
        if not p.exists():
            raise FileNotFoundError(f"Input file not found: {provided}")
        return p
    for name in DEFAULT_INPUTS:
        p = Path(name)
        if p.exists():
            return p
    for ext in ("*.csv", "*.xlsx", "*.xls"):
        matches = list(Path.cwd().glob(ext))
        if matches:
            return matches[0]
    raise FileNotFoundError("No input file found. Provide --input path or place a CSV/XLSX in cwd.")


def read_table(path: Path) -> pd.DataFrame:
    logging.info(f"Reading input file: {path}")
    if path.suffix.lower() in [".xls", ".xlsx"]:
        df = pd.read_excel(path, engine="openpyxl")
    else:
        df = pd.read_csv(path)
    logging.info(f"Read shape: {df.shape}")
    return df


def normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    """
    Normalize column names:
      - convert to str
      - replace unicode spaces (NBSP, etc) with normal space
      - collapse repeated whitespace to one space
      - strip leading/trailing spaces
    """
    newcols = []
    for c in df.columns:
        if not isinstance(c, str):
            c = str(c)
        # replace common unicode spaces with normal space
        c = re.sub(r'[\u00A0\u2000-\u200B]+', ' ', c)
        c = re.sub(r'\s+', ' ', c)  # collapse multiple whitespace
        c = c.strip()
        newcols.append(c)
    df = df.copy()
    df.columns = newcols
    return df


def find_column_like(df: pd.DataFrame, patterns: list) -> str:
    """
    Find first column whose name contains ALL tokens in patterns (case-insensitive).
    Returns the column name or None.
    """
    cols = list(df.columns)
    lowcols = [c.lower() for c in cols]
    for i, c in enumerate(lowcols):
        if all(p.lower() in c for p in patterns):
            return cols[i]
    return None


def safe_numeric(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series, errors="coerce")


# ---------- Cleaning / Flagging ----------
def clean_and_flag(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """
    - Normalize headers
    - Locate required columns robustly
    - Convert PCOS to 0/1
    - Convert numeric fields, flag conversions/imputations
    - Apply Beta-HCG rule: fill missing I with II and vice versa
    - Impute remaining numeric NaNs with median
    Returns cleaned df and mapping of canonical names to actual column names.
    """
    df = normalize_columns(df)

    # locate columns
    col_pc = find_column_like(df, ["pcos"])
    col_i = find_column_like(df, ["i", "beta", "hcg"])
    col_ii = find_column_like(df, ["ii", "beta", "hcg"])
    col_amh = find_column_like(df, ["amh"])

    if not (col_pc and col_i and col_ii and col_amh):
        # attempt alternative heuristics: maybe "I   beta-HCG..." with extra spaces already normalized
        logging.error(f"Could not find required beta-HCG / AMH / PCOS columns. Found: {list(df.columns)}")
        raise KeyError("Required columns not found. Check file headers.")

    logging.info(f"Detected columns -> PCOS: '{col_pc}', I: '{col_i}', II: '{col_ii}', AMH: '{col_amh}'")

    # rename the detected columns to canonical in a copy for easier downstream code
    df = df.rename(columns={
        col_pc: CANON_PCOS,
        col_i: CANON_I,
        col_ii: CANON_II,
        col_amh: CANON_AMH
    }).copy()

    # optional: detect identifier column (Patient File No)
    patient_col = None
    for c in ID_COLS_PREFERRED:
        if c in df.columns:
            patient_col = c
            break

    # setup flags
    df["_flag_manipulated"] = False
    df["_flag_original_missing"] = False

    # PCOS normalization: accept 1/0, 'Yes'/'No' etc.
    df[CANON_PCOS] = df[CANON_PCOS].astype(str).str.strip().replace(
        {"Yes": "1", "No": "0", "yes": "1", "no": "0", "Y": "1", "N": "0", "y": "1", "n": "0"}
    )
    df[CANON_PCOS] = safe_numeric(df[CANON_PCOS])
    pc_missing_mask = df[CANON_PCOS].isna()
    if pc_missing_mask.any():
        logging.info(f"Filling {pc_missing_mask.sum()} missing PCOS labels with 0 (No).")
        df.loc[pc_missing_mask, CANON_PCOS] = 0
        df.loc[pc_missing_mask, "_flag_manipulated"] = True
        df.loc[pc_missing_mask, "_flag_original_missing"] = True
    df[CANON_PCOS] = df[CANON_PCOS].astype(int)

    # Convert numeric columns and detect originally missing
    for c in [CANON_I, CANON_II, CANON_AMH]:
        # mark original non-numeric or missing
        orig_non_numeric = df[c].apply(lambda v: not isinstance(v, (int, float, np.integer, np.floating)) if not pd.isna(v) else True)
        df[c] = safe_numeric(df[c])
        became_na = df[c].isna()
        # any that were converted to NaN or originally missing => flag
        df.loc[became_na, "_flag_manipulated"] = True
        df.loc[became_na, "_flag_original_missing"] = True

    # Beta-HCG rule: if one missing, fill with the other
    i_na = df[CANON_I].isna()
    ii_na = df[CANON_II].isna()
    df.loc[i_na, CANON_I] = df.loc[i_na, CANON_II]
    df.loc[ii_na, CANON_II] = df.loc[ii_na, CANON_I]
    df.loc[i_na | ii_na, "_flag_manipulated"] = True

    # Impute remaining numeric NaNs with median (no NaNs remain)
    numeric_cols = [CANON_I, CANON_II, CANON_AMH]
    imputer = SimpleImputer(strategy="median")
    df[numeric_cols] = imputer.fit_transform(df[numeric_cols])
    # For safety, ensure no NaNs left in these columns
    assert not df[numeric_cols].isna().any().any(), "Imputation failed: NaN remains"

    return df, {"patient_col": patient_col, "mapped": {CANON_PCOS: CANON_PCOS, CANON_I: CANON_I, CANON_II: CANON_II, CANON_AMH: CANON_AMH}}


# ---------- Training & selection ----------
def train_and_select(X: pd.DataFrame, y: pd.Series) -> dict:
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
    logging.info(f"Train/test split sizes: {X_train.shape} / {X_test.shape}")

    pipe_lr = Pipeline([("scaler", StandardScaler()), ("clf", LogisticRegression(max_iter=2000))])
    pipe_rf = Pipeline([("scaler", StandardScaler()), ("clf", RandomForestClassifier(random_state=42))])

    # quick fit Logistic
    pipe_lr.fit(X_train, y_train)

    # GridSearch for RF
    param_grid = {
        "clf__n_estimators": [200, 400],
        "clf__max_depth": [None, 15, 30],
        "clf__class_weight": [None, "balanced"]
    }
    cv = StratifiedKFold(n_splits=4, shuffle=True, random_state=42)
    gs = GridSearchCV(pipe_rf, param_grid, scoring="roc_auc", cv=cv, n_jobs=-1, verbose=1)
    gs.fit(X_train, y_train)
    best_rf = gs.best_estimator_
    logging.info(f"RF best params: {gs.best_params_} best CV score: {gs.best_score_:.4f}")

    # Evaluate both on test
    results = {}
    for name, model in [("LogisticRegression", pipe_lr), ("RandomForest", best_rf)]:
        preds = model.predict(X_test)
        probs = model.predict_proba(X_test)[:, 1] if hasattr(model, "predict_proba") else None
        rpt = classification_report(y_test, preds, output_dict=True)
        auc = float(roc_auc_score(y_test, probs)) if probs is not None else None
        cm = confusion_matrix(y_test, preds).tolist()
        results[name] = {"classification_report": rpt, "roc_auc": auc, "confusion_matrix": cm}
        logging.info(f"{name} - ROC AUC: {auc:.4f}" if auc is not None else f"{name} - No probs available")

    # choose best by roc_auc (if tie pick RF)
    lr_auc = results["LogisticRegression"]["roc_auc"]
    rf_auc = results["RandomForest"]["roc_auc"]
    if rf_auc is not None and lr_auc is not None:
        best_name = "RandomForest" if rf_auc >= lr_auc else "LogisticRegression"
    else:
        best_name = "RandomForest" if rf_auc is not None else "LogisticRegression"

    best_model = best_rf if best_name == "RandomForest" else pipe_lr
    feature_importances = None
    if best_name == "RandomForest":
        rf_clf = best_model.named_steps["clf"]
        feature_importances = dict(zip(X.columns.tolist(), rf_clf.feature_importances_.tolist()))

    return {
        "best_name": best_name,
        "best_model": best_model,
        "results": results,
        "feature_importances": feature_importances
    }


# ---------- Excel export with conditional formatting ----------
def save_cleaned_excel(df: pd.DataFrame, path: Path, patient_col: str = None):
    # choose columns to save: identifiers, canonical columns, flags
    possible_id_cols = [c for c in (ID_COLS_PREFERRED + [patient_col] if patient_col else ID_COLS_PREFERRED) if c in df.columns]
    save_cols = possible_id_cols + [CANON_PCOS, CANON_I, CANON_II, CANON_AMH, "_flag_manipulated", "_flag_original_missing"]
    save_cols = [c for c in save_cols if c in df.columns]
    to_save = df[save_cols].copy()

    writer = pd.ExcelWriter(path, engine="xlsxwriter")
    to_save.to_excel(writer, sheet_name="cleaned", index=False)
    workbook = writer.book
    worksheet = writer.sheets["cleaned"]

    fmt_red = workbook.add_format({"bg_color": "#FFC7CE"})
    fmt_green = workbook.add_format({"bg_color": "#C6EFCE"})

    # Excel rows start at 1 for data (row 0 header)
    for idx, row in to_save.reset_index(drop=True).iterrows():
        excel_row = idx + 1
        # PCOS green takes priority (as requested)
        if int(row.get(CANON_PCOS, 0)) == 1:
            worksheet.set_row(excel_row, cell_format=fmt_green)
        elif bool(row.get("_flag_manipulated", False)):
            worksheet.set_row(excel_row, cell_format=fmt_red)

    writer.close()
    logging.info(f"Saved cleaned Excel with flags to: {path}")


# ---------- Main ----------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", "-i", help="Path to input CSV/XLSX")
    args = parser.parse_args()

    input_path = find_input(args.input)
    df_raw = read_table(input_path)

    # Clean and flag
    df_clean, meta = clean_and_flag(df_raw)
    patient_col = meta.get("patient_col")

    # Prepare X,y
    X = df_clean[[CANON_I, CANON_II, CANON_AMH]].copy()
    y = df_clean[CANON_PCOS].copy()

    logging.info("Starting model training & selection...")
    training_info = train_and_select(X, y)

    # Save best model
    joblib.dump(training_info["best_model"], MODEL_OUT)
    logging.info(f"Saved best model to: {MODEL_OUT}")

    # Save metrics summary
    metrics_payload = {
        "selected_model": training_info["best_name"],
        "results": training_info["results"],
        "feature_importances": training_info["feature_importances"]
    }
    with open(METRICS_JSON, "w") as f:
        json.dump(metrics_payload, f, indent=2)
    logging.info(f"Saved metrics summary to: {METRICS_JSON}")

    # Save cleaned Excel with flags
    save_cleaned_excel(df_clean, CLEANED_OUT_XLSX, patient_col=patient_col)

    logging.info("All done. Outputs in folder: %s", OUT_DIR.resolve())


if __name__ == "__main__":
    main()
