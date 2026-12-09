# Student Mental Health Predictor

Web app that estimates a student's mental health score (0-100) from daily habits
(social media, AI tools, sleep, physical activity, physical health, age, gender, education).

**Live demo:** https://mental-health-predictor-g0zt.onrender.com  
_(free hosting: the first load after inactivity can take about a minute)_

Docs: [Architecture](docs/ARCHITECTURE.md) · [User guide](docs/USER_GUIDE.md) · [API](docs/API.md) · [Market readiness](docs/MARKET_READINESS.md)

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
Reads `data/AI_SocialMedia_Student_Dataset.csv` (16,000 rows), splits it 80/20 (12,800 train / 3,200 test), fits the preprocessing on the training data only, compares Linear Regression (baseline), Decision Tree and Random Forest, and saves the optimized Random Forest pipeline to `final_mental_health_model.pkl`. Results are in `metrics.json`. The full analysis (EDA, comparison, tuning) is in `notebook.ipynb`.

## API
| Method | Path | Description |
|---|---|---|
| GET | `/health` | Health check |
| POST | `/predict` | Body: the 8 student fields (see `/docs`). Returns `predicted_mental_health_score` |

## Results (held-out test set, 3,200 rows)
| Model | MAE | RMSE | R² |
|---|---|---|---|
| Linear Regression (baseline) | 6.33 | 8.01 | 0.24 |
| Decision Tree | 6.92 | 8.87 | 0.07 |
| Random Forest | 6.30 | 7.97 | 0.25 |
| **Optimized Random Forest (final)** | **6.20** | **7.90** | **0.26** |

## Limitations
- The model explains about 26% of the variance; predictions are rough estimates.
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
