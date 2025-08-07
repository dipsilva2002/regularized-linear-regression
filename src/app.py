from utils import db_connect
engine = db_connect()

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression, Lasso
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

df = pd.read_csv("data/raw/demographic_health_data.csv")

df = df.drop(columns=['COUNTY_NAME', 'STATE_NAME'])

y = df['diabetes_prevalence']
X = df.drop(columns=['diabetes_prevalence'])
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)


model = LinearRegression()
model.fit(X_train, y_train)
y_pred = model.predict(X_test)

mae = mean_absolute_error(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
r2 = r2_score(y_test, y_pred)

print("=== Modelo de Regresión Lineal ===")
print(f"MAE: {mae}")
print(f"RMSE: {rmse}")
print(f"R²: {r2}")


alphas = np.linspace(0.0, 10.0, 50)
r2_scores = []

for alpha in alphas:
    lasso = Lasso(alpha=alpha, max_iter=10000)
    lasso.fit(X_train, y_train)
    y_lasso_pred = lasso.predict(X_test)
    r2_scores.append(r2_score(y_test, y_lasso_pred))

plt.figure(figsize=(10, 6))
plt.plot(alphas, r2_scores, marker='o')
plt.title("Evaluación de Lasso con diferentes valores de alpha")
plt.xlabel("Alpha")
plt.ylabel("R²")
plt.grid(True)
plt.savefig("data/processed/lasso_r2_comparison.png")  
plt.show()

df.to_csv("data/processed/cleaned_dataset.csv", index=False)
