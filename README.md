# Student Mental Health Predictor

Web app that estimates a student's mental health score (0-100) from daily habits
(social media, AI tools, sleep, physical activity, physical health, age, gender, education).

**Live demo:** [_(add URL after deployment)_](https://mental-health-predictor-g0zt.onrender.com/)

## Run locally
```
pip install -r requirements.txt
python -m uvicorn app:app --reload
```
Open http://127.0.0.1:8000 (web page) or http://127.0.0.1:8000/docs (API docs).

## Run with Docker
```
docker build -t mental-health .
docker run -p 8000:8000 mental-health
```

## Retrain the model
```
python train_model.py
```
Reads `data/AI_SocialMedia_Student_Dataset.csv`, removes 1,000 duplicate rows, splits 80/20,
compares Linear Regression (baseline) with a tuned Random Forest, and saves the better one
(by cross-validation MAE) to `final_mental_health_model.pkl`. Results are in `metrics.json`.
The full analysis is in `notebook.ipynb`.

## API
| Method | Path | Description |
|---|---|---|
| GET | `/health` | Health check |
| POST | `/predict` | Body: the 8 student fields (see `/docs`). Returns `predicted_mental_health_score` |

## Results (held-out test set, 3,000 rows)
| Model | MAE | RMSE | R² |
|---|---|---|---|
| Linear Regression (baseline) | 6.44 | 8.15 | 0.24 |
| Random Forest (tuned) | 6.49 | 8.21 | 0.23 |

## Limitations
- The model explains about 24% of the variance; predictions are rough estimates.
- The dataset appears synthetic; results may not hold for real students.
- Statistical relationships only, not causal. This is not a medical diagnosis.

## Structure
```
app.py  train_model.py  requirements.txt  Dockerfile  notebook.ipynb
data/   static/ (index.html, style.css, script.js)
```
## Screenshots
![Form](form.jpeg)
![Result](result.jpeg)
![API docs](api-docs.jpeg)
