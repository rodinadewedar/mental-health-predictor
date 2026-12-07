"""Train and save the model. Run:  python train_model.py
Reads data/AI_SocialMedia_Student_Dataset.csv, writes final_mental_health_model.pkl + metrics.json
"""
import json
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# 1) Load + clean. Duplicates must be removed AFTER dropping Student_ID, before the split.
df = pd.read_csv("data/AI_SocialMedia_Student_Dataset.csv").drop(columns=["Student_ID"])
n_dup = int(df.duplicated().sum())
df = df.drop_duplicates().reset_index(drop=True)
print(f"Removed {n_dup} duplicate rows -> {len(df)} rows")

X, y = df.drop(columns=["Mental_Health_Score"]), df["Mental_Health_Score"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 2) Preprocessing lives inside the pipeline (fit on training data only -> no leakage)
num = X.select_dtypes(include="number").columns.tolist()
cat = ["Gender", "Education_Level"]
prep = ColumnTransformer([
    ("num", Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]), num),
    ("cat", Pipeline([("imputer", SimpleImputer(strategy="most_frequent")),
                      ("encoder", OneHotEncoder(handle_unknown="ignore"))]), cat),
])
build = lambda m: Pipeline([("preprocessor", prep), ("model", m)])

def evaluate(name, pipe):
    cv_mae = -cross_val_score(pipe, X_train, y_train, cv=5, scoring="neg_mean_absolute_error").mean()
    pipe.fit(X_train, y_train)
    p = pipe.predict(X_test)
    r = {"model": name, "cv_mae": round(cv_mae, 3),
         "test_mae": round(mean_absolute_error(y_test, p), 3),
         "test_rmse": round(float(np.sqrt(mean_squared_error(y_test, p))), 3),
         "test_r2": round(r2_score(y_test, p), 3)}
    print(r)
    return r

# 3) Baseline (Linear Regression) vs tuned Random Forest
baseline = build(LinearRegression())
rows = [evaluate("Linear Regression (baseline)", baseline)]

grid = GridSearchCV(
    build(RandomForestRegressor(random_state=42, n_jobs=-1)),
    {"model__n_estimators": [200], "model__max_depth": [4, 6, 8], "model__min_samples_leaf": [5, 10, 20]},
    cv=3, scoring="neg_mean_absolute_error", n_jobs=-1).fit(X_train, y_train)
rows.append(evaluate("Random Forest (tuned)", grid.best_estimator_))
print("Best RF params:", grid.best_params_)

# 4) Pick by cross-validation MAE (not by the test set), save the full pipeline
best_row = min(rows, key=lambda r: r["cv_mae"])
best = baseline if best_row["model"].startswith("Linear") else grid.best_estimator_
joblib.dump(best, "final_mental_health_model.pkl")
json.dump({"rows_removed_duplicates": n_dup, "n_rows": len(df), "n_train": len(X_train),
           "n_test": len(X_test), "selected": best_row["model"], "results": rows},
          open("metrics.json", "w"), indent=2)
print("Saved:", best_row["model"])
