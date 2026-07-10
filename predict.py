import os
import warnings
import pandas as pd
import numpy as np
import joblib
import shap

# Suppress sklearn feature name warnings from SHAP evaluations
warnings.filterwarnings("ignore", category=UserWarning)

import config
from preprocessing import clean_raw_data

# Global cache for loaded model, preprocessor, and SHAP explainer to make Streamlit fast
_preprocessor = None
_model = None
_explainer = None
_background_data = None

def load_prediction_artifacts():
    """Loads and caches the trained model, preprocessor, and initializes the SHAP explainer."""
    global _preprocessor, _model, _explainer, _background_data
    
    if _model is not None and _preprocessor is not None:
        return _preprocessor, _model, _explainer
        
    if not os.path.exists(config.PREPROCESSOR_PATH) or not os.path.exists(config.BEST_MODEL_PATH):
        raise FileNotFoundError("Trained model or preprocessor artifact not found. Please run train.py first.")
        
    _preprocessor = joblib.load(config.PREPROCESSOR_PATH)
    _model = joblib.load(config.BEST_MODEL_PATH)
    
    # Load raw dataset to build background data for SHAP if we can
    if os.path.exists(config.DATA_PATH):
        try:
            df_raw = pd.read_csv(config.DATA_PATH)
            df_clean = clean_raw_data(df_raw)
            X = df_clean.drop(columns=[config.TARGET_COL])
            # Fit/transform is already done on the saved preprocessor, we just transform
            X_trans = _preprocessor.transform(X)
            # Sample 100 rows as background data for robust SHAP calculation (works for SVM, KNN, Tree models, etc.)
            _background_data = X_trans.sample(min(100, len(X_trans)), random_state=config.RANDOM_STATE)
        except Exception as e:
            print(f"Warning: could not create background data for SHAP explainer: {e}")
            _background_data = None
            
    # Initialize SHAP explainer
    try:
        if _background_data is not None:
            from sklearn.svm import SVC
            from sklearn.neighbors import KNeighborsClassifier
            if isinstance(_model, (SVC, KNeighborsClassifier)):
                # KernelExplainer is required for SVC/KNN to explain probability output
                def predict_proba_class1(x):
                    return _model.predict_proba(x)[:, 1]
                # Keep background data small (30 samples) to ensure real-time response
                bg_sample = _background_data.sample(min(30, len(_background_data)), random_state=config.RANDOM_STATE)
                _explainer = shap.KernelExplainer(predict_proba_class1, bg_sample)
            else:
                _explainer = shap.Explainer(_model, _background_data)
        else:
            _explainer = shap.Explainer(_model)
    except Exception as e:
        print(f"Warning: SHAP explainer initialization failed: {e}. SHAP explanations will be disabled.")
        _explainer = None
        
    return _preprocessor, _model, _explainer

def predict_single_customer(customer_data: dict):
    """
    Predicts churn risk for a single customer.
    
    Input:
        customer_data: dict, keys are column names of the Telco dataset
    Output:
        result_dict: dict containing:
            - prediction: int (0 or 1)
            - probability: float (0.0 to 1.0)
            - risk_level: str ("Low", "Medium", "High")
            - top_factors: list of dicts with feature names, values, and SHAP impact
            - recommendations: list of strings (actionable business strategies)
    """
    # Load model and preprocessor
    preprocessor, model, explainer = load_prediction_artifacts()
    
    # Convert input dict to DataFrame
    df_input = pd.DataFrame([customer_data])
    
    # Preprocess
    df_clean = clean_raw_data(df_input)
    # Ensure all expected columns are present, fill with default if missing
    expected_cols = config.NUMERICAL_COLS + config.CATEGORICAL_COLS
    for col in expected_cols:
        if col not in df_clean.columns:
            if col in config.NUMERICAL_COLS:
                df_clean[col] = 0.0
            else:
                df_clean[col] = "No"
                
    # Select columns in the correct order
    df_clean = df_clean[expected_cols]
    
    # Transform
    X_trans = preprocessor.transform(df_clean)
    
    # Run prediction
    prob = float(model.predict_proba(X_trans)[0, 1])
    pred = int(model.predict(X_trans)[0])
    
    # Set risk level
    if prob < 0.30:
        risk_level = "Low"
    elif prob < 0.70:
        risk_level = "Medium"
    else:
        risk_level = "High"
        
    # Explain prediction with SHAP
    top_factors = []
    if explainer is not None:
        try:
            # Calculate SHAP values for this instance
            if isinstance(explainer, shap.KernelExplainer):
                # KernelExplainer returns a numpy array of shape (num_samples, num_features)
                raw_shap_values = explainer.shap_values(X_trans, nsamples=100)
                if isinstance(raw_shap_values, list):
                    values = raw_shap_values[0]
                else:
                    values = raw_shap_values
                values = values[0] # Extract first row
            else:
                shap_values = explainer(X_trans)
                values = shap_values.values[0]
                if len(values.shape) > 1 and values.shape[-1] == 2:
                    values = values[:, 1]
                
            # Combine feature names, their scaled values, and their SHAP values
            feature_names = X_trans.columns
            df_shap = pd.DataFrame({
                "feature": feature_names,
                "shap_value": values,
                "value": X_trans.iloc[0].values
            })
            
            # Sort by absolute SHAP value
            df_shap["abs_shap"] = df_shap["shap_value"].abs()
            df_shap = df_shap.sort_values(by="abs_shap", ascending=False).head(5)
            
            for _, row in df_shap.iterrows():
                top_factors.append({
                    "feature": row["feature"],
                    "impact": float(row["shap_value"]),
                    "direction": "increases risk" if row["shap_value"] > 0 else "decreases risk",
                    "scaled_value": float(row["value"])
                })
        except Exception as e:
            print(f"Error computing SHAP values: {e}")
            
    # Business recommendations based on input features and risk level
    recs = []
    if risk_level in ["Medium", "High"]:
        # Check contract
        contract = customer_data.get("Contract", "Month-to-month")
        if contract == "Month-to-month":
            recs.append("Offer a contract upgrade (1-Year or 2-Year plan) with a 15% discount. Monthly contracts are the strongest churn triggers.")
            
        # Check monthly charges
        monthly_charges = float(customer_data.get("MonthlyCharges", 0))
        if monthly_charges > 70:
            recs.append("Customer is paying high monthly charges. Review pricing eligibility for bundles or loyalty discount packages (e.g., $10 off/month).")
            
        # Check internet service and tech support
        internet = customer_data.get("InternetService", "No")
        tech_support = customer_data.get("TechSupport", "No")
        if internet != "No" and tech_support == "No":
            recs.append("Provide a 3-month free trial of Premium Tech Support. Customers with internet service but no tech support churn at a much higher rate.")
            
        # Check tenure
        tenure = int(customer_data.get("tenure", 0))
        if tenure < 6:
            recs.append("Early tenure customer risk. Schedule a proactive onboarding call from the customer success team to address setup difficulties.")
            
        # Check billing
        paperless = customer_data.get("PaperlessBilling", "No")
        payment = customer_data.get("PaymentMethod", "")
        if paperless == "Yes" and "check" in payment.lower():
            recs.append("Encourage autopay registration (Credit Card or Bank Transfer) by offering a one-time $5 billing credit. Checks have higher churn correlation.")
            
        if not recs:
            recs.append("Assign a dedicated customer service representative to perform a check-in call and explore plan options.")
    else:
        recs.append("Maintain current communication. Monitor quarterly usage. Customer is stable with low churn probability.")
        
    return {
        "prediction": pred,
        "probability": prob,
        "risk_level": risk_level,
        "top_factors": top_factors,
        "recommendations": recs
    }

def predict_batch(df_batch: pd.DataFrame) -> pd.DataFrame:
    """
    Predicts churn risk for a batch of customers from a DataFrame.
    """
    preprocessor, model, _ = load_prediction_artifacts()
    
    # Copy DataFrame and clean
    df_clean = clean_raw_data(df_batch)
    
    # Ensure columns order
    expected_cols = config.NUMERICAL_COLS + config.CATEGORICAL_COLS
    for col in expected_cols:
        if col not in df_clean.columns:
            if col in config.NUMERICAL_COLS:
                df_clean[col] = 0.0
            else:
                df_clean[col] = "No"
    df_clean = df_clean[expected_cols]
    
    # Transform
    X_trans = preprocessor.transform(df_clean)
    
    # Predict
    probs = model.predict_proba(X_trans)[:, 1]
    preds = model.predict(X_trans)
    
    # Create output DataFrame
    df_out = df_batch.copy()
    df_out["Churn_Probability"] = probs
    df_out["Churn_Prediction"] = np.where(preds == 1, "Yes", "No")
    
    def get_risk(p):
        if p < 0.3: return "Low"
        elif p < 0.7: return "Medium"
        else: return "High"
        
    df_out["Risk_Level"] = [get_risk(p) for p in probs]
    
    return df_out
