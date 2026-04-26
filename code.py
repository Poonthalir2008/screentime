# Basic Libraries
import numpy as np
import pandas as pd

# Visualization
import matplotlib.pyplot as plt
import seaborn as sns

# Preprocessing
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

# Models
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.tree import DecisionTreeRegressor

# Evaluation
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

import warnings
warnings.filterwarnings("ignore")

sns.set(style="whitegrid")
df = pd.read_csv('/content/Student_Performance_2026.csv')

df.head()
df.drop(columns=['student_ID'], inplace=True)

df.info()
plt.figure(figsize=(12,8))
sns.heatmap(df.drop('Gender', axis=1).corr(), annot=True, cmap='coolwarm')
plt.title("Correlation Heatmap")
plt.show()
X = df.drop('current_sem_CGPA', axis=1)
y = df['current_sem_CGPA']
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
categorical_features = ['Gender']
numeric_features = X.columns.drop('Gender')

preprocessor = ColumnTransformer(
    transformers=[
        ('num', StandardScaler(), numeric_features),
        ('cat', OneHotEncoder(drop='first'), categorical_features)
    ]
)
def evaluate_model(model, X_train, X_test, y_train, y_test):

    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    print("Model:", model.__class__.__name__)
    print("R2 Score:", r2_score(y_test, y_pred))
    print("MAE:", mean_absolute_error(y_test, y_pred))
    print("RMSE:", np.sqrt(mean_squared_error(y_test, y_pred)))
    print("-"*40)

models = [
    LinearRegression(),
    Ridge(alpha=1.0),
    Lasso(alpha=0.01),
    DecisionTreeRegressor(random_state=42),
    RandomForestRegressor(random_state=42),
    GradientBoostingRegressor(random_state=42)
]

for model in models:
    pipe = Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('model', model)
    ])

    evaluate_model(pipe, X_train, X_test, y_train, y_test)
results = []

for model in models:
    pipe = Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('model', model)
    ])

    pipe.fit(X_train, y_train)
    y_pred = pipe.predict(X_test)

    results.append({
        "Model": model.__class__.__name__,
        "R2": r2_score(y_test, y_pred),
        "MAE": mean_absolute_error(y_test, y_pred),
        "RMSE": np.sqrt(mean_squared_error(y_test, y_pred))
    })

results_df = pd.DataFrame(results)
results_df.sort_values(by="R2", ascending=False)
plt.figure(figsize=(8,5))
sns.scatterplot(x='daily_screen_time_hours', y='current_sem_CGPA', data=df)
plt.title("Screen Time vs CGPA")
plt.show()
sns.scatterplot(x='online_study_hours', y='current_sem_CGPA', data=df)
plt.title("Online Study vs CGPA")
plt.show()
sns.scatterplot(x='sleep_hours', y='current_sem_CGPA', data=df)
plt.title("Sleep vs CGPA")
plt.show()
sns.scatterplot(x='attendance_percentage', y='current_sem_CGPA', data=df)
plt.title("Attendance vs CGPA")
plt.show()
sns.scatterplot(x='offline_study_hours', y='current_sem_CGPA', data=df)
plt.title("Offline Study vs CGPA")
plt.show()
sns.boxplot(x='Gender', y='current_sem_CGPA', data=df)
plt.title("Gender vs CGPA")
plt.show()
sns.scatterplot(x='gaming_hours', y='current_sem_CGPA', data=df)
plt.title("Gaming Hours vs CGPA")
plt.show()

df['total_study_hours'] = df['online_study_hours'] + df['offline_study_hours']

sns.scatterplot(x='total_study_hours', y='current_sem_CGPA', data=df)
plt.title("Total Study Hours vs CGPA")
plt.show()
df['total_study_hours'] = df['online_study_hours'] + df['offline_study_hours']

sns.scatterplot(x='total_study_hours', y='current_sem_CGPA', data=df)
plt.title("Total Study Hours vs CGPA")
plt.show()
rf = Pipeline(steps=[
    ('preprocessor', preprocessor),
    ('model', RandomForestRegressor(random_state=42))
])

rf.fit(X_train, y_train)

feature_importance = rf.named_steps['model'].feature_importances_

feature_names = numeric_features.tolist() + ['Gender_Male']

importance_df = pd.DataFrame({
    'Feature': feature_names,
    'Importance': feature_importance
}).sort_values(by='Importance', ascending=False)

plt.figure(figsize=(8,6))
sns.barplot(x='Importance', y='Feature', data=importance_df)
plt.title("Feature Importance")
plt.show()
