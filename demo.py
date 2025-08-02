import numpy as np
import pandas as pd
from collections import Counter
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.impute import SimpleImputer
from sklearn.feature_selection import mutual_info_classif
from sklearn.ensemble import StackingClassifier, RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression
from imblearn.under_sampling import RandomUnderSampler
import joblib

# Load dataset
df = pd.read_csv("hypothyroid.csv")

# Replace '?' with NaN
df.replace('?', np.nan, inplace=True)

# Convert numerical columns to float
numeric_cols = ["age", "TSH", "T3", "TT4", "T4U", "FTI"]
df[numeric_cols] = df[numeric_cols].apply(pd.to_numeric, errors='coerce')

# Convert categorical 't'/'f' to 1/0
binary_cols = df.columns[df.isin(['t', 'f']).any()].tolist()
df[binary_cols] = df[binary_cols].replace({'t': 1, 'f': 0})

# Encode categorical columns
for col in ["sex", "referral_source"]:
    df[col] = LabelEncoder().fit_transform(df[col].astype(str))

# Remove Class 3
df = df[df["Class"] != "3"]
df["Class"] = df["Class"].astype("category").cat.codes

# Drop non-informative columns
df.drop(columns=["TBG_measured", "TBG"], inplace=True, errors='ignore')

# Impute missing values with median
imputer = SimpleImputer(strategy="median")
df[numeric_cols] = imputer.fit_transform(df[numeric_cols])

# Feature Selection using Mutual Information
X = df.drop(columns=["Class"])
y = df["Class"]
mi_scores = mutual_info_classif(X, y, discrete_features="auto")
selected_features = pd.Series(mi_scores, index=X.columns).sort_values(ascending=False).head(15).index.tolist()

# Select features
X_selected = X[selected_features]

# Identify class distribution
class_counts = Counter(y)
minority_class_count = class_counts[2]  # Use Class 2 as reference

print("Original Class Distribution:", class_counts)

# Define sampling strategy based on Class 2 count
sampling_strategy = {0: minority_class_count, 1: minority_class_count, 2: minority_class_count}

# Apply UnderSampling to match Class 2
under_sampler = RandomUnderSampler(sampling_strategy=sampling_strategy, random_state=42)
X_resampled, y_resampled = under_sampler.fit_resample(X_selected, y)

# Check new class distribution
print("Balanced Class Distribution:", Counter(y_resampled))

# Save balanced dataset
balanced_data = pd.concat([pd.DataFrame(X_resampled, columns=selected_features), pd.DataFrame(y_resampled, columns=["Class"])], axis=1)
balanced_data.to_csv("balanced_thyroid_data.csv", index=False)

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(X_resampled, y_resampled, test_size=0.2, random_state=42, stratify=y_resampled)

# Standardize data
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# Save scaler for use in API
joblib.dump(scaler, 'scaler.pkl')

# Define base learners
base_learners = [
    ('decision_tree', DecisionTreeClassifier(max_depth=8, min_samples_split=4, class_weight="balanced", random_state=42)),
    ('random_forest', RandomForestClassifier(n_estimators=200, max_depth=12, class_weight="balanced", random_state=42))
]

# Dynamically set cross-validation folds
min_samples_per_class = min(Counter(y_train).values())
cv_splits = max(2, min_samples_per_class)

cv_strategy = StratifiedKFold(n_splits=cv_splits, shuffle=True, random_state=42)

# Define Stacking Classifier with Logistic Regression as Meta-Learner
stacking_clf = StackingClassifier(
    estimators=base_learners, 
    final_estimator=LogisticRegression(max_iter=5000, class_weight="balanced", random_state=42),
    cv=cv_strategy
)

# Train model
stacking_clf.fit(X_train, y_train)

# Predictions
y_pred = stacking_clf.predict(X_test)

# Evaluation
from sklearn.metrics import accuracy_score, classification_report
accuracy = accuracy_score(y_test, y_pred)
report = classification_report(y_test, y_pred)

print(f"Accuracy: {accuracy:.4f}")
print("Classification Report:\n", report)

# Save the trained model
joblib.dump(stacking_clf, 'optimized_thyroid_model.pkl')

print("✅ Model training complete! Saved as 'optimized_thyroid_model.pkl'.")
