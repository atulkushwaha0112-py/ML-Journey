# %%
import pandas as pd
import numpy as np

import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

# %%
df = pd.read_csv("heart.csv")

print(df.head())

# %%
print(df.shape)
print(df.columns)

# %%
print(df.isnull().sum())

# %%
print("Duplicates:", df.duplicated().sum())

# %%
df = df.drop_duplicates()

# %%
For numerical columns:
df["RestingBP"] = df["RestingBP"].fillna(df["RestingBP"].median())

# %%
# For categorical columns:
df["column_name"] = df["column_name"].fillna(df["column_name"].mode()[0])

# %%
# Remove outliers || here cholestral cant 0 so we  replace 0 with mean
ch_mean = df.loc[df['Cholesterol'] != 0,'Cholesterol'].mean()
df['Cholesterol'] = df['Cholesterol'].replace(0,ch_mean)

# %%
print(df.dtypes)

# %%
sns.countplot(x="Sex", data=df)


# %%
sns.heatmap(df.corr(numeric_only=True), annot=True)

# %%
numerical_cols = df.select_dtypes(include=["int64", "float64"]).columns
categorical_cols = df.select_dtypes(include=["object"]).columns

print("Numerical:", numerical_cols)
print("Categorical:", categorical_cols)

# %%
df.hist(figsize=(12, 8))
plt.show()

# %%
X = df.drop("HeartDisease", axis=1)
y = df["HeartDisease"]

# %%
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42
)

# %%
#Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

numerical_cols = X.select_dtypes(include=["int64", "float64"]).columns
categorical_cols = X.select_dtypes(include=["object"]).columns

preprocessor = ColumnTransformer(
    transformers=[
        ("num", StandardScaler(), numerical_cols),
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_cols)
    ]
)

# %%
X_train_processed = preprocessor.fit_transform(X_train)

X_test_processed = preprocessor.transform(X_test)

# %%
model = LinearRegression()

# %%
model.fit(X_train_processed, y_train)

# %%
y_pred = model.predict(X_test_processed)

# %%
# Convert predictions to DataFrame
predictions = pd.DataFrame({
    "Predicted": y_pred
})

# Save predictions to CSV
predictions.to_csv("y_pred.csv", index=False)


# %%
mae = mean_absolute_error(y_test, y_pred)
print("MAE:", mae)

# %%
r2 = r2_score(y_test, y_pred)
print("R2 Score:", r2)

# %%



