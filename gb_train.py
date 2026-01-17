import pandas as pd
import numpy as np

# sklearn preprocessing
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
# Regression model
from sklearn.ensemble import GradientBoostingRegressor

import pickle

# metrices

from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
import warnings
warnings.filterwarnings("ignore")

df = pd.read_csv('./insurance.csv')

df_cleaned = df.copy()

Q1_bmi = df_cleaned['bmi'].quantile(0.25)
Q3_bmi = df_cleaned['bmi'].quantile(0.75)
IQR_bmi = Q3_bmi - Q1_bmi
lower_bound_bmi = Q1_bmi - 1.5 * IQR_bmi
upper_bound_bmi = Q3_bmi + 1.5 * IQR_bmi

df_cleaned = df_cleaned[(df_cleaned['bmi'] >= lower_bound_bmi) & (
    df_cleaned['bmi'] <= upper_bound_bmi)]

print(f"Original DataFrame shape: {df.shape}")
print(
    f"Cleaned DataFrame shape (after removing BMI outliers): {df_cleaned.shape}")

X = df_cleaned.drop('charges', axis=1)
y = df_cleaned['charges']

numerical_features = X.select_dtypes(include=['int64', 'float64']).columns
categorical_features = X.select_dtypes(include=['object']).columns

print(f"Numerical Feature : {numerical_features}")
print(f"Categorical Feature : {categorical_features}")

num_tranformer = Pipeline(
    steps=[
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler())
    ]
)
# Categorical
cat_tranformer = Pipeline(
    steps=[
        ('imputer', SimpleImputer(strategy='most_frequent')),
        ('encoder', OneHotEncoder(handle_unknown='ignore'))
    ]
)
# combine them
preprocessor = ColumnTransformer(
    transformers=[
        ('num', num_tranformer, numerical_features),
        ('cat', cat_tranformer, categorical_features)
    ]
)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42)

gb_pipeline = Pipeline(
    [
        ('preprocessor', preprocessor),
        ('model', GradientBoostingRegressor(n_estimators=100, random_state=42))
    ]
)

gb_pipeline.fit(X_train, y_train)
y_pred = gb_pipeline.predict(X_test)

rmse = np.sqrt(mean_squared_error(y_test, y_pred))
r2 = r2_score(y_test, y_pred)
mae = mean_absolute_error(y_test, y_pred)

print(f"Gradient Boosting Performance:")
print(f"RMSE: {rmse}")
print(f"R2 Score: {r2}")
print(f"MAE: {mae}")

# Save the model
with open('medical_charge_model.pkl', 'wb') as f:
  pickle.dump(gb_pipeline, f)

print("Model saved as medical_charge_model.pkl")
