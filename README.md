# House Price Prediction - MLOps Project

Predicts the price of a house (in lakh rupees) from area, bedrooms, age and location.

## MLOps lifecycle followed

| Stage | What we do in this project | File / tool |
|---|---|---|
| 1. Data collection | Create the house dataset | `make_data.py` |
| 2. Preprocessing | One-hot encode location, 80/20 split | `src/train.py` |
| 3. Training | Random Forest, fixed random seed | `src/train.py` |
| 4. Evaluation | R2 score and mean absolute error | `src/train.py` |
| 5. Versioning | Code in Git, data and model in DVC (A3) | Git, DVC |
| 6. Deployment | REST API in a container (A5) | FastAPI, Docker |
| 7. Monitoring | Drift report every month (A9) | Evidently |

## Branching strategy

- `main`: only tested code. Nobody commits here directly.
- `dev`: all finished features are joined and tested here.
- `feature/<name>`: one branch for one task.

## How to run

    python -m venv venv
    venv\Scripts\activate          (Windows)  |  source venv/bin/activate (Linux/Mac)
    pip install -r requirements.txt
    python make_data.py 1000 42 data/houses.csv
    python src/train.py
