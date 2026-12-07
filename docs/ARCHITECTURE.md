# Architecture

```
Browser (static/index.html, style.css, script.js)
        |  POST /predict  (JSON)
        v
FastAPI  (app.py)  -- validates input with Pydantic
        |
        v
scikit-learn Pipeline (final_mental_health_model.pkl)
   [imputer -> scaler / one-hot encoder] -> [regression model]
        |
        v
{"predicted_mental_health_score": 73.47}
```

## Components
| Part | File | Role |
|---|---|---|
| Frontend | `static/` | Form, client-side validation, result gauge and explanation |
| API | `app.py` | `/predict`, `/health`, serves the web page |
| Model | `final_mental_health_model.pkl` | One pipeline: preprocessing + model, so raw form values go straight in |
| Training | `train_model.py`, `notebook.ipynb` | Cleaning, split, model comparison, saving |
| Deployment | `Dockerfile`, `requirements.txt` | Reproducible setup, hosted on Render |

## ML pipeline
1. Load CSV (16,000 rows), drop `Student_ID`.
2. Remove 1,000 exact duplicate rows (15,000 remain) **before** splitting, to avoid leakage between train and test.
3. 80/20 split (12,000 train / 3,000 test).
4. Preprocessing fitted on training data only: median imputation + standard scaling for numbers, most-frequent imputation + one-hot encoding for Gender and Education level.
5. Baseline: Linear Regression. Compared with a tuned Random Forest (GridSearchCV).
6. Final model chosen by cross-validation MAE, not by the test set.

## Design decisions
- Preprocessing lives inside the saved pipeline so the API and training can never drift apart.
- The API and the page share one URL, so no CORS or address configuration is needed.
- Pinned versions in `requirements.txt` so the pickled model loads reliably.
