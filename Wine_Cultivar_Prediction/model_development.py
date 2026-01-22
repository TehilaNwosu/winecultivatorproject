"""
Wine Cultivar Origin Prediction System - Model Development
This script develops a multiclass classification model to predict wine cultivar
based on selected chemical properties using Random Forest Classifier.

Selected Features (6 out of 13):
1. alcohol
2. malic_acid
3. ash
4. total_phenols
5. flavanoids
6. color_intensity
"""

import numpy as np
import pandas as pd
from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report
import joblib
import os

# ========================================
# 1. LOAD THE WINE DATASET
# ========================================
print("=" * 60)
print("WINE CULTIVAR ORIGIN PREDICTION SYSTEM")
print("=" * 60)
print("\n1. Loading Wine Dataset...")

wine_data = load_wine()
X = pd.DataFrame(wine_data.data, columns=wine_data.feature_names)
y = pd.Series(wine_data.target, name='cultivar')

print(f"Dataset shape: {X.shape}")
print(f"Number of samples: {len(X)}")
print(f"Number of features: {X.shape[1]}")
print(f"Number of classes: {len(np.unique(y))}")
print(f"Classes: {np.unique(y)}")

# ========================================
# 2. FEATURE SELECTION (Select 6 features)
# ========================================
print("\n2. Feature Selection...")

# Selected 6 features from the available features
selected_features = [
    'alcohol',
    'malic_acid',
    'ash',
    'total_phenols',
    'flavanoids',
    'color_intensity'
]

X_selected = X[selected_features].copy()

print(f"Selected features ({len(selected_features)}):")
for i, feature in enumerate(selected_features, 1):
    print(f"   {i}. {feature}")

print(f"\nSelected data shape: {X_selected.shape}")

# ========================================
# 3. CHECK FOR MISSING VALUES
# ========================================
print("\n3. Checking for Missing Values...")

missing_values = X_selected.isnull().sum().sum()
print(f"Missing values: {missing_values}")

if missing_values > 0:
    print("Handling missing values by removing them...")
    X_selected = X_selected.dropna()
    y = y.loc[X_selected.index]
    print(f"Data shape after removing missing values: {X_selected.shape}")

# ========================================
# 4. SPLIT DATA INTO TRAIN AND TEST SETS
# ========================================
print("\n4. Splitting Data...")

X_train, X_test, y_train, y_test = train_test_split(
    X_selected, y, test_size=0.2, random_state=42, stratify=y
)

print(f"Training set size: {X_train.shape[0]} samples")
print(f"Test set size: {X_test.shape[0]} samples")
print(f"Train-Test Split: 80-20")

# ========================================
# 5. FEATURE SCALING (StandardScaler)
# ========================================
print("\n5. Feature Scaling (StandardScaler)...")

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print("Features scaled using StandardScaler")
print(f"Scaled training data shape: {X_train_scaled.shape}")

# ========================================
# 6. TRAIN THE MODEL (Random Forest Classifier)
# ========================================
print("\n6. Training Random Forest Classifier...")

model = RandomForestClassifier(
    n_estimators=100,
    random_state=42,
    n_jobs=-1,
    max_depth=10
)

model.fit(X_train_scaled, y_train)
print("Model training completed!")

# ========================================
# 7. MAKE PREDICTIONS
# ========================================
print("\n7. Making Predictions on Test Set...")

y_pred = model.predict(X_test_scaled)
print(f"Predictions made for {len(y_pred)} test samples")

# ========================================
# 8. EVALUATE THE MODEL
# ========================================
print("\n8. Model Evaluation")
print("=" * 60)

# Accuracy
accuracy = accuracy_score(y_test, y_pred)
print(f"\nAccuracy: {accuracy:.4f}")

# Precision, Recall, F1-Score (weighted)
precision_weighted = precision_score(y_test, y_pred, average='weighted')
recall_weighted = recall_score(y_test, y_pred, average='weighted')
f1_weighted = f1_score(y_test, y_pred, average='weighted')

print(f"Precision (weighted): {precision_weighted:.4f}")
print(f"Recall (weighted): {recall_weighted:.4f}")
print(f"F1-Score (weighted): {f1_weighted:.4f}")

# Precision, Recall, F1-Score (macro)
precision_macro = precision_score(y_test, y_pred, average='macro')
recall_macro = recall_score(y_test, y_pred, average='macro')
f1_macro = f1_score(y_test, y_pred, average='macro')

print(f"\nPrecision (macro): {precision_macro:.4f}")
print(f"Recall (macro): {recall_macro:.4f}")
print(f"F1-Score (macro): {f1_macro:.4f}")

# Classification Report
print("\n" + "=" * 60)
print("Classification Report:")
print("=" * 60)
print(classification_report(y_test, y_pred, target_names=[
    'Cultivar 1', 'Cultivar 2', 'Cultivar 3'
]))

# ========================================
# 9. SAVE MODEL AND SCALER
# ========================================
print("\n9. Saving Model and Scaler...")

# Create models directory if it doesn't exist
models_dir = os.path.join(os.path.dirname(__file__), 'models')
os.makedirs(models_dir, exist_ok=True)

# Save model
model_path = os.path.join(models_dir, 'wine_model.joblib')
joblib.dump(model, model_path)
print(f"Model saved to: {model_path}")

# Save scaler
scaler_path = os.path.join(models_dir, 'wine_scaler.joblib')
joblib.dump(scaler, scaler_path)
print(f"Scaler saved to: {scaler_path}")

# Save feature names for later use
features_path = os.path.join(models_dir, 'feature_names.joblib')
joblib.dump(selected_features, features_path)
print(f"Feature names saved to: {features_path}")

print("\n" + "=" * 60)
print("MODEL DEVELOPMENT COMPLETED SUCCESSFULLY!")
print("=" * 60)
print(f"\nModel Accuracy: {accuracy:.2%}")
print(f"Files saved in: {models_dir}/")
print("\nYou can now run the Flask app (app.py) to use this model!")
