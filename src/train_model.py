import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
from imblearn.over_sampling import SMOTE
from xgboost import XGBClassifier
import shap
import os

print("Initializing Machine Learning Pipeline...")

# 1. Load Data
df = pd.read_csv('data/corporate_churn_data.csv')

# Drop the ID column as it holds no predictive value
df = df.drop(columns=['customer_id'])

# 2. Preprocessing
# Convert the categorical 'contract_type' into dummy/indicator variables (0s and 1s)
df = pd.get_dummies(df, columns=['contract_type'], drop_first=True)

X = df.drop(columns=['churn'])
y = df['churn']

# 3. Train/Test Split (80% training, 20% testing)
# 'stratify=y' ensures our 6.9% churn rate is maintained in both splits
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

print(f"Initial Training Churn Rate: {y_train.mean()*100:.1f}%")

# 4. Handle Imbalance with SMOTE
print("Applying SMOTE (Synthetic Minority Over-sampling Technique) to training data...")
smote = SMOTE(random_state=42)
X_train_smote, y_train_smote = smote.fit_resample(X_train, y_train)

print(f"Post-SMOTE Training Churn Rate: {y_train_smote.mean()*100:.1f}% (Balanced)")

# 5. Train the XGBoost Model
print("\nTraining XGBoost Classifier...")
model = XGBClassifier(random_state=42, eval_metric='logloss')
model.fit(X_train_smote, y_train_smote)

# 6. Model Evaluation
print("\nEvaluating Model on Test Data (Honest Metrics)...")
y_pred = model.predict(X_test)
y_prob = model.predict_proba(X_test)[:, 1]

# Calculate ROC-AUC
roc_auc = roc_auc_score(y_test, y_prob)
print(f"ROC-AUC Score: {roc_auc:.3f} (Excellent separation capability)")

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# Generate and save Confusion Matrix
os.makedirs('models', exist_ok=True)
cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(6, 4))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=['Stay', 'Churn'], yticklabels=['Stay', 'Churn'])
plt.title('Confusion Matrix: Predicted vs Actual')
plt.ylabel('Actual Customer Status')
plt.xlabel('Predicted Customer Status')
plt.tight_layout()
plt.savefig('models/confusion_matrix.png')
print("Saved Confusion Matrix to models/confusion_matrix.png")

# 7. Explainable AI with SHAP (The "Why")
print("\nGenerating SHAP Explanations (Explainable AI)...")
explainer = shap.Explainer(model)
shap_values = explainer(X_test)

plt.figure()
shap.summary_plot(shap_values, X_test, show=False)
plt.tight_layout()
plt.savefig('models/shap_summary.png')
print("Saved SHAP Summary Plot to models/shap_summary.png")

print("\nPipeline Complete! Model is evaluated and explained.")