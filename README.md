# 📉 Corporate Customer Churn Predictor — Explainable AI

An end-to-end machine learning project designed to predict customer churn in a subscription-based corporate environment.

The project focuses on two practical machine learning challenges: **severe class imbalance** and **model explainability**. Instead of relying only on accuracy, the model is evaluated using business-relevant metrics such as ROC-AUC and recall, while SHAP is used to explain the factors contributing to churn predictions.

## 🏗️ Architecture & Technologies

* **Language:** Python 3
* **Data Processing:** Pandas, NumPy
* **Machine Learning:** Scikit-learn, XGBoost
* **Imbalanced Data Handling:** imbalanced-learn, SMOTE
* **Explainable AI:** SHAP
* **Visualization:** Matplotlib, Seaborn

## 🔄 Project Architecture

```text
Synthetic Customer Data
        ↓
Data Generation
(generate_data.py)
        ↓
Data Preprocessing
        ↓
Train / Test Split
        ↓
SMOTE
(Imbalanced Data Handling)
        ↓
XGBoost Classifier
        ↓
Model Evaluation
        ↓
SHAP Explainability
        ↓
Business Insights
```

## ⚙️ Pipeline Process

### 1. Synthetic Data Generation

**File:** `src/generate_data.py`

The project generates a synthetic dataset containing **10,000 customer records** designed to represent a subscription-based corporate environment.

Example customer attributes include:

* Customer tenure
* Contract type
* Billing information
* Support ticket history
* Customer activity
* Churn status

The generated dataset intentionally contains a significant class imbalance, with approximately **6.9% of customers represented as churners**.

This provides a realistic scenario where simply predicting the majority class could produce misleadingly high accuracy.

### 2. Handling Class Imbalance

Customer churn is an imbalanced classification problem because the number of customers who leave is usually much smaller than the number who stay.

To address this, the project uses:

**SMOTE — Synthetic Minority Over-sampling Technique**

SMOTE is applied to the training data to increase representation of the minority churn class and help the model learn patterns associated with customers who are likely to leave.

### 3. Model Training

**File:** `src/train_model.py`

The primary prediction model is an **XGBoost Classifier (`XGBClassifier`)**.

The model learns relationships between customer characteristics and churn behavior and produces a probability/risk estimate for each customer.

### 4. Model Evaluation

Because the dataset is highly imbalanced, raw accuracy is not treated as the primary performance measure.

The model is evaluated using metrics such as:

* ROC-AUC
* Recall
* Precision
* Confusion Matrix
* Classification Report

The resulting model achieved approximately:

| Metric       |             Result |
| ------------ | -----------------: |
| ROC-AUC      |          **0.939** |
| Churn Recall |            **77%** |
| Dataset Size | **10,000 records** |
| Churn Rate   |           **6.9%** |

The **77% recall** means the model successfully identified approximately 77% of the actual churn cases in the evaluation set.

### 5. Explainable AI with SHAP

Machine learning predictions are more useful to businesses when stakeholders can understand **why** a customer was classified as high risk.

The project uses **SHAP (SHapley Additive exPlanations)** to interpret model predictions.

SHAP helps identify the contribution of individual features to the model's predictions.

Important churn drivers include factors such as:

* Month-to-month contracts
* Number of support tickets
* Customer tenure
* Billing characteristics
* Customer engagement

This makes the model more useful for business decision-making rather than treating it as a black-box prediction system.

## 📊 Business Use Case

A subscription company can use this system to identify customers who are at higher risk of leaving.

For example:

```text
Customer
   ↓
Model Prediction
   ↓
Churn Probability
   ↓
Risk Classification
   ↓
SHAP Explanation
   ↓
Targeted Retention Action
```

Possible business actions include:

* Offering retention incentives
* Contacting high-risk customers
* Improving customer support
* Reviewing contract options
* Identifying recurring service problems

## 📁 Project Structure

```text
customer_churn_predictor/
│
├── src/
│   ├── generate_data.py
│   └── train_model.py
│
├── data/
│   └── ...
│
├── models/
│   └── ...
│
├── requirements.txt
├── .gitignore
└── README.md
```

> The exact generated files may vary depending on the implementation and model-training workflow.

## 🚀 How to Run Locally

### 1. Clone the Repository

```bash
git clone https://github.com/rajmore151/customer_churn_predictor.git
cd customer_churn_predictor
```

### 2. Create a Virtual Environment

```bash
python -m venv venv
```

### 3. Activate the Virtual Environment

**Windows PowerShell:**

```powershell
venv\Scripts\activate
```

**Mac/Linux:**

```bash
source venv/bin/activate
```

### 4. Install Dependencies

```bash
pip install -r requirements.txt
```

### 5. Generate the Dataset

```bash
python src/generate_data.py
```

### 6. Train and Evaluate the Model

```bash
python src/train_model.py
```

The training script performs preprocessing, handles class imbalance, trains the XGBoost model, evaluates its performance, and generates SHAP-based explanations.

## 📈 Key Learning Outcomes

This project demonstrates practical experience with:

* Binary classification
* Imbalanced datasets
* SMOTE
* XGBoost
* Model evaluation
* ROC-AUC and recall
* Feature importance
* Explainable AI
* SHAP
* Data preprocessing
* Python machine learning workflows
* Reproducible project structure

## ⚠️ Important Note

This project uses **synthetically generated data** for demonstration and learning purposes.

The reported model performance should therefore not be interpreted as production performance on real customer data.

A production implementation would require validation using historical customer data, careful feature engineering, monitoring for data drift, and regular model evaluation.

## 🔮 Future Improvements

Potential extensions include:

* Adding a Streamlit prediction dashboard
* Accepting individual customer information for real-time predictions
* Hyperparameter optimization
* Cross-validation
* Probability calibration
* Model monitoring
* Feature drift detection
* Connecting the model to a real customer database
* Deploying the model as an API
* Adding automated ML testing
* Comparing XGBoost with Logistic Regression, Random Forest, and other classifiers

## 👨‍💻 Author

**Raj More**

BE Electronics & Telecommunication Engineering — 2026

GitHub: `https://github.com/rajmore151/customer_churn_predictor`

---

⭐ This project demonstrates an end-to-end approach to **machine learning, imbalanced classification, model evaluation, and Explainable AI**.
