"""Train and save the final model (same steps and settings as notebook.ipynb).

Run:  python train_model.py
Reads data/AI_SocialMedia_Student_Dataset.csv
Writes final_mental_health_model.pkl and metrics.json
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
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeRegressor

# 1) Load data and drop the ID column
df = pd.read_csv("data/AI_SocialMedia_Student_Dataset.csv").drop(columns=["Student_ID"])
X = df.drop(columns=["Mental_Health_Score"])
y = df["Mental_Health_Score"]

# 2) Train / test split (80% / 20%)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
print("Train:", X_train.shape, "Test:", X_test.shape)

# 3) Preprocessing (fitted on the training data only)
numerical_features = X.select_dtypes(include="number").columns.tolist()
categorical_features = ["Gender", "Education_Level"]
preprocessor = ColumnTransformer([
    ("num", Pipeline([("imputer", SimpleImputer(strategy="median")),
                      ("scaler", StandardScaler())]), numerical_features),
    ("cat", Pipeline([("imputer", SimpleImputer(strategy="most_frequent")),
                      ("encoder", OneHotEncoder(handle_unknown="ignore"))]), categorical_features),
])
X_train_p = preprocessor.fit_transform(X_train)
X_test_p = preprocessor.transform(X_test)


def scores(name, model):
    pred = model.predict(X_test_p)
    row = {"model": name,
           "mae": round(float(mean_absolute_error(y_test, pred)), 3),
           "rmse": round(float(np.sqrt(mean_squared_error(y_test, pred))), 3),
           "r2": round(float(r2_score(y_test, pred)), 3)}
    print(row)
    return row


# 4) Baseline and comparison models
linear = LinearRegression().fit(X_train_p, y_train)
tree = DecisionTreeRegressor(random_state=42, max_depth=10).fit(X_train_p, y_train)
forest = RandomForestRegressor(n_estimators=100, random_state=42, max_depth=10, n_jobs=-1).fit(X_train_p, y_train)
results = [scores("Linear Regression (baseline)", linear),
           scores("Decision Tree", tree),
           scores("Random Forest", forest)]

# 5) Optimized Random Forest. These parameters come from the GridSearchCV
#    (3-fold CV, MAE) in notebook.ipynb section 6.
best_params = {"n_estimators": 200, "max_depth": 15, "min_samples_split": 2, "min_samples_leaf": 2}
best_rf = RandomForestRegressor(random_state=42, n_jobs=-1, **best_params).fit(X_train_p, y_train)
results.append(scores("Optimized Random Forest", best_rf))

# 6) Save the final model: preprocessing + optimized Random Forest in one pipeline
final_pipeline = Pipeline([("preprocessor", preprocessor), ("model", best_rf)])
final_pipeline.fit(X_train, y_train)
# xz compression keeps the file small enough (about 13 MB) for GitHub uploads
joblib.dump(final_pipeline, "final_mental_health_model.pkl", compress=("xz", 3))

json.dump({"n_rows": len(df), "n_train": len(X_train), "n_test": len(X_test),
           "selected": "Optimized Random Forest", "best_params": best_params,
           "results": results}, open("metrics.json", "w"), indent=2)
print("Saved final_mental_health_model.pkl")
