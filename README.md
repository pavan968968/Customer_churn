# Customer Churn Prediction System

A production-quality, end-to-end Machine Learning system that predicts customer churn using demographics, financial metrics, and service usage features. Built with Scikit-learn, XGBoost, SHAP for model explainability, and Streamlit for an interactive dashboard.

---

## 📌 Project Overview

This repository demonstrates the complete machine learning lifecycle, from raw data ingestion to an interactive dashboard. It uses the **IBM Telco Customer Churn dataset** to build classification models that identify high-risk customer profiles, explains why a customer is predicted to churn via SHAP (SHapley Additive exPlanations) values, and recommends dynamic retention strategies.

### Key Features
- **Data Preprocessing & Cleaning**: Implements custom cleaning logic to handle missing data types (e.g. converting `TotalCharges` strings to numeric, filling new user total charges with `0.0`).
- **Feature Engineering Pipeline**: Custom Scikit-learn transformer class (`CustomerFeatureTransformer`) that integrates feature creation (`AverageMonthlySpending`, `ServiceCount`, `TenureGroup`, `HasInternet`, and `ContractDurationGroup`), scaling, and encoding, avoiding data leakage during cross-validation.
- **Model Comparison Dashboard**: Compares Logistic Regression, Decision Tree, Random Forest, KNN, SVM, Gradient Boosting, and XGBoost classifiers.
- **Hyperparameter Tuning**: Performs automated `GridSearchCV` optimization focused on optimizing F1-score to handle class imbalance (~26% churn, ~74% non-churn).
- **Explainability (SHAP)**: Explains local single-customer predictions and highlights key features influencing client risk.
- **Interactive UI (Streamlit)**: Complete business dashboard including a single customer risk calculator, batch prediction processor, performance charts, and automated retention recommendations.

---

## 🛠️ Technologies Used
- **Programming Language**: Python 3.11+
- **Machine Learning**: Scikit-learn, XGBoost
- **Data Engineering**: Pandas, NumPy
- **Explainability**: SHAP (SHapley Additive exPlanations)
- **Model Serialization**: Joblib
- **Frontend App**: Streamlit
- **Visualization**: Matplotlib, Seaborn

---

## 📂 Project Structure

```
customer_churn/
├── data/
│   └── Telco-Customer-Churn.csv         # Raw dataset (downloaded automatically)
├── models/
│   ├── best_model.joblib                # Trained best-performing classifier
│   └── preprocessor.joblib              # Fitted preprocessing pipeline & scaler
├── reports/
│   └── model_comparison.csv             # Metrics comparisons across models
├── images/
│   ├── confusion_matrix.png             # Performance metric plot
│   ├── roc_curve.png                    # ROC curve plot
│   └── pr_curve.png                     # PR curve plot
├── app.py                               # Interactive Streamlit dashboard
├── train.py                             # ML pipeline training and orchestration
├── predict.py                           # Inference module and SHAP calculations
├── preprocessing.py                     # Data cleaning and custom transformers
├── config.py                            # Constants, seeds, and paths
├── requirements.txt                     # Library dependencies
├── .gitignore                           # Excluded files
└── README.md                            # Professional documentation (this file)
```

---

## ⚙️ Installation & Setup

1. **Clone or navigate to the repository directory**:
   ```bash
   cd customer_churn
   ```

2. **Set up a virtual environment (recommended)**:
   ```bash
   python -m venv venv
   # On Windows:
   .\venv\Scripts\activate
   # On macOS/Linux:
   source venv/bin/activate
   ```

3. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

---

## 🚀 Usage

### 1. Run Model Training
The model training pipeline automatically downloads the raw dataset, runs preprocessing, trains baseline classifiers, optimizes hyperparameters for the best performer, and saves the serialized models and charts.
```bash
python train.py
```

### 2. Start the Interactive Dashboard
Launch the interactive Streamlit application locally:
```bash
streamlit run app.py
```
This opens a web browser at `http://localhost:8501`.

---

## 📊 Model Comparison Results

When running `train.py`, baseline models are trained and evaluated on a 20% stratified test set. You can view the baseline results in the dashboard. The primary metric used to optimize is **F1-score** because it maintains a balance between Precision and Recall.

Tuned model evaluations on the test split:
- **Confusion Matrix**: Visualizes True Positives, False Positives, True Negatives, and False Negatives.
- **ROC Curve**: Tracks the True Positive Rate against the False Positive Rate.
- **Precision-Recall Curve**: Evaluates classifier performance under heavy class imbalance.

---

## 🔮 Future Improvements
1. **SMOTE**: Integrate synthetic minority over-sampling technique to handle class imbalance prior to training.
2. **Dynamic Explainability (Global SHAP)**: Display interactive global beeswarm plots directly on the dashboard.
3. **CI/CD Integration**: Add GitHub Actions workflow to run code linters and unit tests automatically.
4. **Docker Support**: Containerize the app for immediate cloud deployment.
