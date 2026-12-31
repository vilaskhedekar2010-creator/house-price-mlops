import pickle
from pathlib import Path

import pandas as pd
from sklearn.compose import make_column_transformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder

# 1. Data collection
df = pd.read_csv(Path("data") / "houses.csv")
X, y = df.drop(columns="price_lakh"), df["price_lakh"]

# 2. Split: 80% training, 20% testing
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 3. Preprocessing + model in one pipeline
encoder = make_column_transformer(
    (OneHotEncoder(handle_unknown="ignore"), ["location"]), remainder="passthrough"
)
model = make_pipeline(encoder, RandomForestRegressor(n_estimators=50, random_state=42))
model.fit(X_train, y_train)

# 4. Evaluation
pred = model.predict(X_test)
print(f"R2 score : {r2_score(y_test, pred):.4f}")
print(f"MAE      : {mean_absolute_error(y_test, pred):.2f} lakh")

# 5. Save the model
Path("models").mkdir(exist_ok=True)
with open("models/house_model.pkl", "wb") as f:
    pickle.dump(model, f)
print("Model saved to models/house_model.pkl")
