import os

# Reproducibility
RANDOM_STATE = 42

# Directories
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
MODELS_DIR = os.path.join(BASE_DIR, "models")
REPORTS_DIR = os.path.join(BASE_DIR, "reports")
IMAGES_DIR = os.path.join(BASE_DIR, "images")

# Create directories if they don't exist
for d in [DATA_DIR, MODELS_DIR, REPORTS_DIR, IMAGES_DIR]:
    os.makedirs(d, exist_ok=True)

# Paths
DATA_PATH = os.path.join(DATA_DIR, "Telco-Customer-Churn.csv")
BEST_MODEL_PATH = os.path.join(MODELS_DIR, "best_model.joblib")
PREPROCESSOR_PATH = os.path.join(MODELS_DIR, "preprocessor.joblib")
COMPARISON_REPORT_PATH = os.path.join(REPORTS_DIR, "model_comparison.csv")

# Remote URL for IBM Telco Customer Churn dataset
DATASET_URL = "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv"

# Dataset Column Definitions
TARGET_COL = "Churn"

# Numerical Columns (before feature engineering)
NUMERICAL_COLS = ["tenure", "MonthlyCharges", "TotalCharges"]

# Categorical Columns (excluding Churn and customerID)
CATEGORICAL_COLS = [
    "gender",
    "SeniorCitizen",  # Represented as 0/1, but fits categorical behavior
    "Partner",
    "Dependents",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod"
]
