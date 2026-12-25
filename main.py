import os
import warnings
from pathlib import Path

os.environ["LOKY_MAX_CPU_COUNT"] = str(os.cpu_count() or 4)
warnings.filterwarnings("ignore", category=UserWarning, module="joblib")

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (
    ExtraTreesRegressor,
    HistGradientBoostingRegressor,
    RandomForestRegressor,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

BASE_DIR = Path(__file__).resolve().parent
OUT_DIR = BASE_DIR / "outputs"
OUT_DIR.mkdir(exist_ok=True)

DATA_PATH = BASE_DIR / "data.csv"
MODEL_PATH = OUT_DIR / "ev_fiyat_modeli.joblib"
SQFT_TO_M2 = 0.0929


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["sqft_living_m2"] = out["sqft_living"] * SQFT_TO_M2
    out["sqft_lot_m2"] = out["sqft_lot"] * SQFT_TO_M2
    out["sqft_above_m2"] = out["sqft_above"] * SQFT_TO_M2
    out["sqft_basement_m2"] = out["sqft_basement"] * SQFT_TO_M2

    ref_year = int(out["yr_built"].max())
    out["house_age"] = (ref_year - out["yr_built"]).clip(lower=0)
    out["was_renovated"] = (out["yr_renovated"] > 0).astype(int)
    effective_year = np.where(out["yr_renovated"] > 0, out["yr_renovated"], out["yr_built"])
    out["effective_age"] = np.clip(ref_year - effective_year, 0, None)
    out["living_to_lot_ratio"] = out["sqft_living_m2"] / (out["sqft_lot_m2"] + 1.0)
    out["total_rooms"] = out["bedrooms"] + out["bathrooms"]
    out["bath_per_bed"] = out["bathrooms"] / out["bedrooms"].replace(0, np.nan)
    out["has_basement"] = (out["sqft_basement_m2"] > 0).astype(int)
    out["statezip_code"] = out["statezip"].astype(str).str.extract(r"(\d{5})").fillna("00000")
    return out


def save_eda_plots(df_clean: pd.DataFrame, num_cols: list[str]) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    sns.histplot(df_clean["price"], bins=40, ax=axes[0])
    axes[0].set_title("Fiyat Dağılımı (price > 0)")
    sns.histplot(np.log1p(df_clean["price"]), bins=40, ax=axes[1])
    axes[1].set_title("log1p(price) Dağılımı")
    plt.tight_layout()
    plt.savefig(OUT_DIR / "eda_price_dist.png", dpi=150)
    plt.close()

    plt.figure(figsize=(10, 7))
    cols = [c for c in num_cols if c in df_clean.columns] + ["price"]
    sns.heatmap(df_clean[cols].corr(numeric_only=True), annot=True, fmt=".2f", cmap="coolwarm")
    plt.title("Korelasyon Matrisi")
    plt.tight_layout()
    plt.savefig(OUT_DIR / "eda_correlation.png", dpi=150)
    plt.close()


def make_pipeline(num_cols: list[str], cat_cols: list[str], reg) -> Pipeline:
    num_pipe = Pipeline([
        ("imp", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    cat_pipe = Pipeline([
        ("imp", SimpleImputer(strategy="most_frequent")),
        ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    prep = ColumnTransformer([
        ("num", num_pipe, num_cols),
        ("cat", cat_pipe, cat_cols),
    ])
    return Pipeline([("prep", prep), ("reg", reg)])


def run_regression() -> None:
    df = pd.read_csv(DATA_PATH)
    drop_cols = ["date", "waterfront", "view", "street", "country"]
    df = df.drop(columns=[c for c in drop_cols if c in df.columns]).dropna(subset=["price"])
    df = df[df["price"] > 0].copy()

    low_p, high_p = df["price"].quantile([0.01, 0.99])
    low_s, high_s = df["sqft_living"].quantile([0.005, 0.995])
    df_clean = df[df["price"].between(low_p, high_p) & df["sqft_living"].between(low_s, high_s)].copy()
    df_clean = build_features(df_clean)

    num_cols = [
        "bedrooms", "bathrooms", "sqft_living_m2", "sqft_lot_m2",
        "sqft_above_m2", "sqft_basement_m2", "floors", "condition",
        "house_age", "was_renovated", "effective_age", "living_to_lot_ratio",
        "total_rooms", "bath_per_bed", "has_basement",
    ]
    cat_cols = ["city", "statezip_code"]

    save_eda_plots(df_clean, num_cols)

    X = df_clean[num_cols + cat_cols]
    y_raw = df_clean["price"].astype(float)
    y_log = np.log1p(y_raw)

    X_train, X_test, y_log_train, y_log_test, y_raw_train, y_raw_test = train_test_split(
        X, y_log, y_raw, test_size=0.2, random_state=42
    )

    models = [
        ("Ridge", Ridge(alpha=3.0)),
        ("RandomForest", RandomForestRegressor(n_estimators=300, min_samples_leaf=2, n_jobs=-1, random_state=42)),
        ("ExtraTrees", ExtraTreesRegressor(n_estimators=300, min_samples_leaf=2, n_jobs=-1, random_state=42)),
        ("HistGB_Tuned", HistGradientBoostingRegressor(
            learning_rate=0.04,
            max_iter=500,
            max_depth=7,
            min_samples_leaf=20,
            l2_regularization=1.0,
            random_state=42,
        )),
    ]

    rows = []
    best_pipe = None
    best_pred_log = None
    best_r2 = -np.inf

    for name, reg in models:
        pipe = make_pipeline(num_cols, cat_cols, reg)
        pipe.fit(X_train, y_log_train)

        pred_log = pipe.predict(X_test)
        pred_real = np.clip(np.expm1(pred_log), 0, None)

        mae = mean_absolute_error(y_raw_test, pred_real)
        rmse = root_mean_squared_error(y_raw_test, pred_real)
        r2_log = r2_score(y_log_test, pred_log)
        r2_real = r2_score(y_raw_test, pred_real)

        rows.append({
            "model": name,
            "MAE": round(mae, 0),
            "RMSE": round(rmse, 0),
            "R2_log": round(r2_log, 4),
            "R2_real": round(r2_real, 4),
        })

        if r2_real > best_r2:
            best_r2 = r2_real
            best_pipe = pipe
            best_pred_log = pred_log

    results_df = pd.DataFrame(rows).sort_values("R2_real", ascending=False)
    results_df.to_csv(OUT_DIR / "model_comparison.csv", index=False)
    print(results_df.to_string(index=False))

    residuals = y_log_test - best_pred_log
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    axes[0].scatter(y_log_test, best_pred_log, alpha=0.35, s=12)
    lims = [min(y_log_test.min(), best_pred_log.min()), max(y_log_test.max(), best_pred_log.max())]
    axes[0].plot(lims, lims, "r--", linewidth=1.5)
    axes[0].set_title("Gerçek vs Tahmin (log1p price)")
    axes[0].set_xlabel("Gerçek")
    axes[0].set_ylabel("Tahmin")

    axes[1].scatter(best_pred_log, residuals, alpha=0.35, s=12)
    axes[1].axhline(0, color="r", linestyle="--", linewidth=1.5)
    axes[1].set_title("Residual Plot")
    axes[1].set_xlabel("Tahmin (log1p price)")
    axes[1].set_ylabel("Hata (Gerçek - Tahmin)")

    plt.tight_layout()
    plt.savefig(OUT_DIR / "regression_results.png", dpi=150)
    plt.close()

    ref_year = int(df_clean["yr_built"].max())
    joblib.dump({"model": best_pipe, "ref_year": ref_year}, MODEL_PATH)
    print(f"\nÇıktılar kaydedildi -> {OUT_DIR}")


def predict_house(ev: dict) -> float:
    bundle = joblib.load(MODEL_PATH)
    model, ref_year = bundle["model"], bundle["ref_year"]

    living_m2 = ev["living_m2"]
    lot_m2 = ev["lot_m2"]
    basement_m2 = ev.get("basement_m2", 0.0)
    yr_renovated = ev.get("yr_renovated", 0)
    eff_year = yr_renovated if yr_renovated > 0 else ev["yr_built"]

    row = pd.DataFrame([{
        "bedrooms": ev["bedrooms"],
        "bathrooms": ev["bathrooms"],
        "sqft_living_m2": living_m2,
        "sqft_lot_m2": lot_m2,
        "sqft_above_m2": max(living_m2 - basement_m2, 0.0),
        "sqft_basement_m2": basement_m2,
        "floors": ev["floors"],
        "condition": ev["condition"],
        "house_age": max(ref_year - ev["yr_built"], 0),
        "was_renovated": 1 if yr_renovated > 0 else 0,
        "effective_age": max(ref_year - eff_year, 0),
        "living_to_lot_ratio": living_m2 / (lot_m2 + 1.0),
        "total_rooms": ev["bedrooms"] + ev["bathrooms"],
        "bath_per_bed": ev["bathrooms"] / ev["bedrooms"] if ev["bedrooms"] > 0 else np.nan,
        "has_basement": 1 if basement_m2 > 0 else 0,
        "city": ev["city"],
        "statezip_code": str(ev["statezip_code"]),
    }])
    return max(float(np.expm1(model.predict(row)[0])), 0.0)


if __name__ == "__main__":
    run_regression()
    sample_price = predict_house({
        "bedrooms": 3, "bathrooms": 1.0, "living_m2": 120, "lot_m2": 120,
        "basement_m2": 0, "floors": 1, "condition": 4,
        "yr_built": 2010, "yr_renovated": 2015,
        "city": "Seattle", "statezip_code": "98115",
    })
    print(f"Örnek tahmin: ${sample_price:,.0f}")