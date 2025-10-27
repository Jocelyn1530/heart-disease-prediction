import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
import xgboost as xgb
import joblib
import os

print("=" * 80)
print("🚀 Training Heart Disease Prediction Models")
print("=" * 80)

# Create Models directory if it doesn't exist
os.makedirs('Models', exist_ok=True)

# Load data from UCI repository
print("\n📥 Loading data from UCI repository...")
url = "https://archive.ics.uci.edu/ml/machine-learning-databases/heart-disease/processed.cleveland.data"

columns = [
    'age', 'sex', 'cp', 'trestbps', 'chol', 'fbs', 'restecg',
    'thalach', 'exang', 'oldpeak', 'slope', 'ca', 'thal', 'target'
]

try:
    df = pd.read_csv(url, names=columns, na_values='?')
    print(f"✅ Data loaded successfully! Shape: {df.shape}")
except Exception as e:
    print(f"❌ Error loading data: {e}")
    exit(1)

# Data preprocessing
print("\n🔧 Preprocessing data...")
df = df.dropna()

# Binary classification (0 = no disease, 1 = disease)
df['binary_target'] = (df['target'] > 0).astype(int)

# Severity classification (0 = no disease, 1-4 = severity levels)
df['severity_target'] = df['target'].copy()

# Features and targets
X = df.drop(['target', 'binary_target', 'severity_target'], axis=1)
y_binary = df['binary_target']
y_severity = df['severity_target']

print(f"Features shape: {X.shape}")
print(f"Binary target distribution:\n{y_binary.value_counts()}")
print(f"Severity target distribution:\n{y_severity.value_counts()}")

# Save feature names
print("\n💾 Saving feature names...")
joblib.dump(X.columns.tolist(), 'Models/feature_names.joblib')
print("✅ Feature names saved!")

# Split data
print("\n✂️ Splitting data into train/test sets...")
X_train_bin, X_test_bin, y_train_bin, y_test_bin = train_test_split(
    X, y_binary, test_size=0.2, random_state=42, stratify=y_binary
)

X_train_sev, X_test_sev, y_train_sev, y_test_sev = train_test_split(
    X, y_severity, test_size=0.2, random_state=42, stratify=y_severity
)

# Scale features
print("\n📏 Scaling features...")
scaler = StandardScaler()
X_train_bin_scaled = scaler.fit_transform(X_train_bin)
X_test_bin_scaled = scaler.transform(X_test_bin)

X_train_sev_scaled = scaler.transform(X_train_sev)
X_test_sev_scaled = scaler.transform(X_test_sev)

joblib.dump(scaler, 'Models/scaler.joblib')
print("✅ Scaler saved!")

# Train Binary Classification Model
print("\n🤖 Training Binary Classification Model (Gradient Boosting)...")
binary_model = GradientBoostingClassifier(
    n_estimators=100,
    learning_rate=0.1,
    max_depth=3,
    random_state=42
)
binary_model.fit(X_train_bin_scaled, y_train_bin)

binary_score = binary_model.score(X_test_bin_scaled, y_test_bin)
print(f"✅ Binary model trained! Accuracy: {binary_score:.4f}")

joblib.dump(binary_model, 'Models/heart_disease_binary_model.joblib')
print("💾 Binary model saved!")

# Train Severity Classification Model
print("\n🤖 Training Severity Classification Model (XGBoost)...")
severity_model = xgb.XGBClassifier(
    n_estimators=100,
    learning_rate=0.1,
    max_depth=3,
    random_state=42,
    eval_metric='mlogloss'
)
severity_model.fit(X_train_sev_scaled, y_train_sev)

severity_score = severity_model.score(X_test_sev_scaled, y_test_sev)
print(f"✅ Severity model trained! Accuracy: {severity_score:.4f}")

joblib.dump(severity_model, 'Models/heart_disease_severity_model.joblib')
print("💾 Severity model saved!")

# Verify all files are saved
print("\n" + "=" * 80)
print("✅ ALL MODELS TRAINED AND SAVED SUCCESSFULLY!")
print("=" * 80)
print("\n📁 Saved files:")
for filename in ['heart_disease_binary_model.joblib', 
                 'heart_disease_severity_model.joblib',
                 'scaler.joblib',
                 'feature_names.joblib']:
    filepath = os.path.join('Models', filename)
    if os.path.exists(filepath):
        size = os.path.getsize(filepath) / 1024  # KB
        print(f"   ✓ {filename} ({size:.2f} KB)")
    else:
        print(f"   ✗ {filename} (NOT FOUND!)")

print("\n🎉 You can now run: python app.py")
print("=" * 80)