import pandas as pd
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.preprocessing import StandardScaler, OneHotEncoder
import config

def clean_raw_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Cleans raw customer churn data.
    - Standardizes column names
    - Corrects data types (TotalCharges to float, handling whitespaces)
    - Encodes Target variable (Churn) to 1/0
    - Drops customerID
    """
    df = df.copy()
    
    # Strip spaces from column names and string columns
    df.columns = [col.strip() for col in df.columns]
    
    # Strip spaces from string values
    for col in df.select_dtypes(include="object").columns:
        df[col] = df[col].astype(str).str.strip()
        
    # Drop customerID if it exists
    if "customerID" in df.columns:
        df = df.drop(columns=["customerID"])
        
    # Handle TotalCharges missing values (spaces/empty)
    if "TotalCharges" in df.columns:
        # Replace empty strings with NaN, then fillna with 0.0 (since new customers have tenure=0)
        df["TotalCharges"] = df["TotalCharges"].replace("", np.nan)
        df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
        df["TotalCharges"] = df["TotalCharges"].fillna(0.0)
        
    # Convert SeniorCitizen to string category if it is numeric
    if "SeniorCitizen" in df.columns:
        df["SeniorCitizen"] = df["SeniorCitizen"].astype(str)
        
    # Encode target variable
    if config.TARGET_COL in df.columns:
        df[config.TARGET_COL] = df[config.TARGET_COL].map({"Yes": 1, "No": 0})
        
    return df

class CustomerFeatureTransformer(BaseEstimator, TransformerMixin):
    """
    Custom transformer that integrates feature engineering, categorical encoding, and numerical scaling.
    Inherits from BaseEstimator and TransformerMixin to integrate into scikit-learn workflows.
    """
    def __init__(self):
        self.scaler = StandardScaler()
        # handle_unknown='ignore' ensures robustness for deployment predictions
        self.encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
        self.num_cols = []
        self.cat_cols = []
        self.feature_names_out_ = None
        
    def _engineer_features(self, X: pd.DataFrame) -> pd.DataFrame:
        """
        Creates engineered features:
        - AverageMonthlySpending
        - ServiceCount
        - TenureGroup
        - HasInternet
        - ContractDurationGroup
        """
        X = X.copy()
        
        # 1. Average Monthly Spending (TotalCharges / tenure, avoiding divide by zero)
        X["AverageMonthlySpending"] = X["TotalCharges"] / (X["tenure"] + 1)
        
        # 2. Service Count: Sum of yes/no services
        services = [
            "PhoneService", "MultipleLines", "OnlineSecurity", "OnlineBackup",
            "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies"
        ]
        
        service_count = np.zeros(len(X))
        for service in services:
            if service in X.columns:
                service_count += (X[service] == "Yes").astype(int)
                
        # Include InternetService if it is Fiber or DSL
        if "InternetService" in X.columns:
            service_count += X["InternetService"].isin(["DSL", "Fiber optic"]).astype(int)
            
        X["ServiceCount"] = service_count
        
        # 3. Tenure Group
        # bin tenure: 0-12, 12-24, 24-48, 48-60, 60+
        def get_tenure_group(t):
            if t <= 12: return "0-12"
            elif t <= 24: return "12-24"
            elif t <= 48: return "24-48"
            elif t <= 60: return "48-60"
            else: return "60+"
            
        X["TenureGroup"] = X["tenure"].apply(get_tenure_group)
        
        # 4. HasInternet
        if "InternetService" in X.columns:
            X["HasInternet"] = (X["InternetService"] != "No").astype(int)
        else:
            X["HasInternet"] = 0
            
        # 5. ContractDurationGroup (Months)
        contract_map = {"Month-to-month": 1, "One year": 12, "Two year": 24}
        if "Contract" in X.columns:
            X["ContractDurationGroup"] = X["Contract"].map(contract_map).fillna(1)
        else:
            X["ContractDurationGroup"] = 1
            
        return X

    def fit(self, X: pd.DataFrame, y=None):
        # Engineer features to get the final columns
        X_eng = self._engineer_features(X)
        
        # Determine numerical and categorical columns for training
        # Drop target if present
        if config.TARGET_COL in X_eng.columns:
            X_eng = X_eng.drop(columns=[config.TARGET_COL])
            
        self.num_cols = ["tenure", "MonthlyCharges", "TotalCharges", "AverageMonthlySpending", "ServiceCount", "ContractDurationGroup", "HasInternet"]
        self.cat_cols = [c for c in X_eng.columns if c not in self.num_cols]
        
        # Fit scaling on numerical columns
        self.scaler.fit(X_eng[self.num_cols])
        
        # Fit encoding on categorical columns
        self.encoder.fit(X_eng[self.cat_cols])
        
        # Build list of output feature names
        cat_feature_names = list(self.encoder.get_feature_names_out(self.cat_cols))
        self.feature_names_out_ = self.num_cols + cat_feature_names
        
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X_eng = self._engineer_features(X)
        
        # Drop target if present
        if config.TARGET_COL in X_eng.columns:
            X_eng = X_eng.drop(columns=[config.TARGET_COL])
            
        # Scale numerical columns
        scaled_num = self.scaler.transform(X_eng[self.num_cols])
        
        # Encode categorical columns
        encoded_cat = self.encoder.transform(X_eng[self.cat_cols])
        
        # Combine numerical and categorical features
        combined_features = np.hstack((scaled_num, encoded_cat))
        
        # Reconstruct DataFrame with correct column names for model training and explainability
        cat_feature_names = list(self.encoder.get_feature_names_out(self.cat_cols))
        feature_names = self.num_cols + cat_feature_names
        
        return pd.DataFrame(combined_features, columns=feature_names, index=X.index)
        
    def get_feature_names_out(self, input_features=None):
        return self.feature_names_out_
