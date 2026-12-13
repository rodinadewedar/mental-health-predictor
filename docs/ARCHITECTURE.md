# Architecture
# System Architecture

![System Architecture](docs/Arch.jpg)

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
| Model | `final_mental_health_model.pkl` | One pipeline: preprocessing + optimized Random Forest, so raw form values go straight in |
| Training | `train_model.py`, `notebook.ipynb` | Cleaning, split, model comparison, saving |
| Deployment | `Dockerfile`, `requirements.txt` | Reproducible setup, hosted on Render |

## ML pipeline
1. Load the CSV (16,000 rows, 10 columns) and drop `Student_ID`.
2. 80/20 split (12,800 train / 3,200 test).
3. Preprocessing fitted on training data only: median imputation + standard scaling for numbers, most-frequent imputation + one-hot encoding for Gender and Education level.
4. Baseline: Linear Regression. Compared with a Decision Tree and a Random Forest.
5. Random Forest tuned with GridSearchCV (3-fold cross-validation, MAE).
6. The optimized Random Forest is saved together with the preprocessing in one pipeline.

## Design decisions
- Preprocessing lives inside the saved pipeline so the API and training can never drift apart.
- The API and the page share one URL, so no CORS or address configuration is needed.
- Pinned versions in `requirements.txt` so the pickled model loads reliably.
