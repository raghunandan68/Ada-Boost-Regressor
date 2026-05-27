import streamlit as st
import pandas as pd
import numpy as np
import os
import pickle

from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split, RandomizedSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.ensemble import AdaBoostRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

import matplotlib.pyplot as plt
import seaborn as sns

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

RAW_DIR = os.path.join(BASE_DIR, "data", "raw")
CLEAN_DIR = os.path.join(BASE_DIR, "data", "cleaned")
MODEL_DIR = os.path.join(BASE_DIR, "models")

os.makedirs(RAW_DIR, exist_ok=True)
os.makedirs(CLEAN_DIR, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)

st.set_page_config(page_title="AdaBoost Regressor", layout="wide")

st.title("AdaBoost Regression with Boston Housing Dataset")

st.header("1. Data Ingestion")

@st.cache_data
def load_data():
    data = fetch_openml(name="boston", version=1, as_frame=True)
    df = data.frame
    raw_path = os.path.join(RAW_DIR, "boston_dataset.csv")
    df.to_csv(raw_path, index=False)
    np.random.seed(42)
    for col in df.columns[:-1]: df.loc[df.sample(frac=0.1).index, col] = np.nan
    return df

df = load_data()

st.success("Boston Housing Dataset Loaded Successfully")

st.dataframe(df, use_container_width=True)

st.header("2. Data Cleaning")

strategy = st.selectbox("Missing Value Strategy", ["Mean", "Median", "Most Frequent", "Drop Rows"])

df_clean = df.copy()

if strategy == "Drop Rows":
    df_clean = df_clean.dropna()
else:
    fill_map = {"Mean": "mean", "Median": "median", "Most Frequent": "most_frequent"}
    imputer = SimpleImputer(strategy=fill_map[strategy])
    cols = df_clean.select_dtypes(include=np.number).columns
    df_clean[cols] = imputer.fit_transform(df_clean[cols])

st.dataframe(df_clean, use_container_width=True)

if st.button("Save Cleaned Dataset"):
    path = os.path.join(CLEAN_DIR, "cleaned_boston_dataset.csv")
    df_clean.to_csv(path, index=False)
    st.success("Dataset Saved Successfully")

st.header("3. Load Cleaned Dataset")

files = [f for f in os.listdir(CLEAN_DIR) if "boston_dataset" in f]

if not files:
    st.warning("No cleaned dataset found")
    st.stop()

file = st.selectbox("Select Dataset", files)

data = pd.read_csv(os.path.join(CLEAN_DIR, file))

st.dataframe(data, use_container_width=True)

st.sidebar.header("Model Settings")

n_iter = st.sidebar.slider("Random Search Iterations", 5, 50, 20)
cv_folds = st.sidebar.slider("Cross Validation Folds", 2, 10, 5)
test_size = st.sidebar.slider("Test Size", 0.1, 0.5, 0.25)
random_state = st.sidebar.slider("Random State", 1, 100, 42)
scoring = st.sidebar.selectbox("Scoring Metric", ["r2", "neg_mean_absolute_error", "neg_mean_squared_error"])

X = data.drop(columns=["MEDV"])
y = data["MEDV"]

imputer = SimpleImputer(strategy="mean")
X = imputer.fit_transform(X)

scaler = StandardScaler()
X = scaler.fit_transform(X)

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=random_state)

base_tree = DecisionTreeRegressor(max_depth=4, random_state=random_state)

param_grid = {
    "n_estimators": [50, 100, 200, 300, 500],
    "learning_rate": [0.01, 0.1, 0.5, 1.0],
    "loss": ["linear", "square", "exponential"]
}

st.header("4. Randomized Search CV Training")

model = AdaBoostRegressor(estimator=base_tree, random_state=random_state)

search = RandomizedSearchCV(
    estimator=model,
    param_distributions=param_grid,
    n_iter=n_iter,
    cv=cv_folds,
    scoring=scoring,
    n_jobs=-1,
    random_state=random_state
)

search.fit(X_train, y_train)

best_model = search.best_estimator_

pred = best_model.predict(X_test)

mae = mean_absolute_error(y_test, pred)
mse = mean_squared_error(y_test, pred)
rmse = np.sqrt(mse)
r2 = r2_score(y_test, pred)

st.success(f"R2 Score: {r2:.2f}")

st.write("MAE:", mae)
st.write("MSE:", mse)
st.write("RMSE:", rmse)

st.write("Best Parameters:", search.best_params_)
st.write("Best CV Score:", search.best_score_)

st.header("5. Actual vs Predicted")

df_pred = pd.DataFrame({"Actual": y_test.values[:20], "Predicted": pred[:20]})
st.dataframe(df_pred, use_container_width=True)

fig, ax = plt.subplots(figsize=(8, 6))
sns.scatterplot(x=y_test, y=pred, ax=ax)
ax.set_title("Actual vs Predicted")
st.pyplot(fig)

st.header("6. Feature Importance")

importance = pd.DataFrame({
    "Feature": data.drop(columns=["MEDV"]).columns,
    "Importance": best_model.feature_importances_
}).sort_values(by="Importance", ascending=False)

fig2, ax2 = plt.subplots(figsize=(10, 6))
sns.barplot(data=importance, x="Importance", y="Feature", ax=ax2)
ax2.set_title("Feature Importance")
st.pyplot(fig2)

st.dataframe(importance, use_container_width=True)

st.header("7. Save Model")

model_path = os.path.join(MODEL_DIR, "adaboost_boston_regressor.pkl")

with open(model_path, "wb") as f:
    pickle.dump(best_model, f)

st.success(f"Model Saved At: {model_path}")

st.header("8. Sample Predictions")

sample = pd.DataFrame({"Actual": y_test.values[:10], "Predicted": pred[:10]})
st.dataframe(sample, use_container_width=True)