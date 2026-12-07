# API

Base URL: `https://mental-health-predictor-g0zt.onrender.com` (interactive docs at `/docs`)

## GET /health
Returns `{"status": "ok"}`.

## POST /predict
Request body (JSON):

| Field | Type | Allowed |
|---|---|---|
| Age | int | 13-25 |
| Gender | string | Male, Female, Non-binary |
| Education_Level | string | High School, College, University |
| Daily_Social_Media_Hours | float | 0-24 |
| Daily_AI_Tool_Usage_Hours | float | 0-24 |
| Sleep_Hours | float | 0-24 |
| Physical_Activity_Hours | float | 0-24 |
| Physical_Health_Score | float | 0-100 |

Example:
```
curl -X POST https://mental-health-predictor-g0zt.onrender.com/predict \
  -H "Content-Type: application/json" \
  -d '{"Age":19,"Gender":"Male","Education_Level":"University","Daily_Social_Media_Hours":5.3,"Daily_AI_Tool_Usage_Hours":1.2,"Sleep_Hours":7.3,"Physical_Activity_Hours":1.4,"Physical_Health_Score":70}'
```
Response: `{"predicted_mental_health_score": 73.47}`

Invalid input returns HTTP 422 with details of the failing field.
