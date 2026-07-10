import os
import subprocess
import pandas as pd
import numpy as np
import streamlit as st
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

import config
from preprocessing import clean_raw_data
from predict import predict_single_customer, predict_batch, load_prediction_artifacts

# Page Configuration
st.set_page_config(
    page_title="Customer Churn Prediction System",
    page_icon="🎯",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for Premium Design Aesthetics
st.markdown("""
<style>
    /* Main Layout */
    .reportview-container {
        background: #f8f9fa;
    }
    
    /* Sleek Cards */
    .metric-card {
        background-color: white;
        border-radius: 12px;
        padding: 20px;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.05), 0 1px 3px rgba(0, 0, 0, 0.02);
        border-left: 5px solid #4e73df;
        margin-bottom: 20px;
    }
    
    .metric-card-title {
        font-size: 14px;
        color: #858796;
        text-transform: uppercase;
        font-weight: bold;
        margin-bottom: 5px;
    }
    
    .metric-card-value {
        font-size: 28px;
        font-weight: 700;
        color: #5a5c69;
    }
    
    /* Risk Levels styling */
    .risk-high {
        background-color: #fce8e6;
        color: #c5221f;
        padding: 15px;
        border-radius: 8px;
        border-left: 6px solid #d93025;
        font-weight: bold;
    }
    .risk-medium {
        background-color: #fef7e0;
        color: #b06000;
        padding: 15px;
        border-radius: 8px;
        border-left: 6px solid #f9ab00;
        font-weight: bold;
    }
    .risk-low {
        background-color: #e6f4ea;
        color: #137333;
        padding: 15px;
        border-radius: 8px;
        border-left: 6px solid #1e8e3e;
        font-weight: bold;
    }
    
    /* Recommendations Card */
    .recommendation-box {
        background-color: #f1f3f4;
        border-radius: 8px;
        padding: 15px;
        border-left: 6px solid #5f6368;
        margin-top: 10px;
    }
</style>
""", unsafe_allow_html=True)

# Helper function to check if models are trained
def check_models_trained():
    return os.path.exists(config.BEST_MODEL_PATH) and os.path.exists(config.PREPROCESSOR_PATH)

def run_training_subprocess():
    """Runs train.py and yields logs in real time."""
    process = subprocess.Popen(
        ["python", "train.py"],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1
    )
    for line in iter(process.stdout.readline, ""):
        yield line
    process.stdout.close()
    return_code = process.wait()
    if return_code != 0:
        yield f"\nERROR: train.py exited with code {return_code}"

# App Sidebar Header
st.sidebar.markdown("<h1 style='text-align: center; color: #4e73df;'>🎯 ChurnEngine</h1>", unsafe_allow_html=True)
st.sidebar.markdown("<p style='text-align: center; font-style: italic;'>Enterprise Churn Risk Management System</p>", unsafe_allow_html=True)
st.sidebar.markdown("---")

# Active Tab Selection in Sidebar
app_mode = st.sidebar.radio(
    "Navigate System",
    ["System Dashboard", "Single Customer Predictor", "Batch Predictor", "Model Benchmarks", "Exploratory Data Analysis", "Retrain Models"]
)

st.sidebar.markdown("---")
st.sidebar.info(
    "**Version**: 1.0.0\n"
    "**Backend**: Scikit-Learn & XGBoost\n"
    "**Explainability**: SHAP Local Explainer"
)

# ----------------- Tab 1: System Dashboard -----------------
if app_mode == "System Dashboard":
    st.markdown("## 📊 System Dashboard")
    st.markdown("Real-time view of customer demographics, metrics summary, and business risk statistics.")
    
    if not os.path.exists(config.DATA_PATH):
        st.warning("⚠️ Dataset not found. Please navigate to the **Retrain Models** tab to download data and train the model first.")
    else:
        df = pd.read_csv(config.DATA_PATH)
        df_clean = clean_raw_data(df)
        
        # Calculate stats
        total_customers = len(df)
        churn_rate = (df["Churn"] == "Yes").mean() * 100
        avg_monthly = df["MonthlyCharges"].mean()
        avg_tenure = df["tenure"].mean()
        
        # Layout metrics
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.markdown(f"""
            <div class="metric-card" style="border-left-color: #4e73df;">
                <div class="metric-card-title">Total Customers</div>
                <div class="metric-card-value">{total_customers:,}</div>
            </div>
            """, unsafe_allow_html=True)
        with col2:
            st.markdown(f"""
            <div class="metric-card" style="border-left-color: #e74a3b;">
                <div class="metric-card-title">Average Churn Rate</div>
                <div class="metric-card-value">{churn_rate:.2f}%</div>
            </div>
            """, unsafe_allow_html=True)
        with col3:
            st.markdown(f"""
            <div class="metric-card" style="border-left-color: #1cc88a;">
                <div class="metric-card-title">Avg Monthly Charges</div>
                <div class="metric-card-value">${avg_monthly:.2f}</div>
            </div>
            """, unsafe_allow_html=True)
        with col4:
            st.markdown(f"""
            <div class="metric-card" style="border-left-color: #f6c23e;">
                <div class="metric-card-title">Avg Tenure (Months)</div>
                <div class="metric-card-value">{avg_tenure:.1f} m</div>
            </div>
            """, unsafe_allow_html=True)
            
        st.markdown("### 📈 Key Highlights")
        col_left, col_right = st.columns(2)
        
        with col_left:
            st.markdown("#### Churn by Contract Type")
            contract_churn = pd.crosstab(df["Contract"], df["Churn"], normalize="index") * 100
            fig, ax = plt.subplots(figsize=(6, 3.5))
            contract_churn.plot(kind="bar", stacked=True, color=["#4e73df", "#e74a3b"], ax=ax)
            ax.set_title("Churn Rate (%) by Contract Type")
            ax.set_ylabel("Percentage (%)")
            ax.set_xlabel("Contract Type")
            ax.legend(["No Churn", "Churn"], loc="lower left")
            plt.xticks(rotation=0)
            plt.tight_layout()
            st.pyplot(fig)
            
        with col_right:
            st.markdown("#### Churn by Internet Service")
            internet_churn = pd.crosstab(df["InternetService"], df["Churn"], normalize="index") * 100
            fig, ax = plt.subplots(figsize=(6, 3.5))
            internet_churn.plot(kind="bar", stacked=True, color=["#1cc88a", "#e74a3b"], ax=ax)
            ax.set_title("Churn Rate (%) by Internet Service")
            ax.set_ylabel("Percentage (%)")
            ax.set_xlabel("Internet Service")
            ax.legend(["No Churn", "Churn"], loc="lower left")
            plt.xticks(rotation=0)
            plt.tight_layout()
            st.pyplot(fig)

# ----------------- Tab 2: Single Customer Predictor -----------------
elif app_mode == "Single Customer Predictor":
    st.markdown("## 🎯 Single Customer Churn Risk Predictor")
    st.markdown("Input customer attributes below to determine their probability of churn and obtain tailored mitigation suggestions.")
    
    if not check_models_trained():
        st.error("❌ Trained model artifacts not found. Please navigate to the **Retrain Models** tab and run model training first.")
    else:
        # Form layout
        with st.form("customer_input_form"):
            col1, col2, col3 = st.columns(3)
            
            with col1:
                st.subheader("Demographics")
                gender = st.selectbox("Gender", ["Female", "Male"])
                senior_citizen = st.selectbox("Senior Citizen (Age >= 65)", ["No", "Yes"])
                partner = st.selectbox("Has Partner", ["Yes", "No"])
                dependents = st.selectbox("Has Dependents", ["Yes", "No"])
                
            with col2:
                st.subheader("Account & Billing")
                tenure = st.slider("Tenure (Months)", min_value=0, max_value=72, value=12)
                contract = st.selectbox("Contract Type", ["Month-to-month", "One year", "Two year"])
                paperless_billing = st.selectbox("Paperless Billing", ["Yes", "No"])
                payment_method = st.selectbox(
                    "Payment Method",
                    [
                        "Electronic check",
                        "Mailed check",
                        "Bank transfer (automatic)",
                        "Credit card (automatic)"
                    ]
                )
                
            with col3:
                st.subheader("Services & Charges")
                phone_service = st.selectbox("Phone Service", ["Yes", "No"])
                multiple_lines = st.selectbox("Multiple Lines", ["No", "Yes", "No phone service"])
                internet_service = st.selectbox("Internet Service Type", ["Fiber optic", "DSL", "No"])
                
                # Dynamic options based on internet service
                if internet_service != "No":
                    online_security = st.selectbox("Online Security Service", ["No", "Yes"])
                    online_backup = st.selectbox("Online Backup Service", ["No", "Yes"])
                    device_protection = st.selectbox("Device Protection", ["No", "Yes"])
                    tech_support = st.selectbox("Tech Support Service", ["No", "Yes"])
                    streaming_tv = st.selectbox("Streaming TV", ["No", "Yes"])
                    streaming_movies = st.selectbox("Streaming Movies", ["No", "Yes"])
                else:
                    online_security = "No internet service"
                    online_backup = "No internet service"
                    device_protection = "No internet service"
                    tech_support = "No internet service"
                    streaming_tv = "No internet service"
                    streaming_movies = "No internet service"
                
                # Charge sliders
                monthly_charges = st.slider("Monthly Charges ($)", min_value=18.0, max_value=120.0, value=65.0)
                
                # Auto calculate TotalCharges with option to manually override
                calc_total = tenure * monthly_charges
                total_charges = st.number_input("Total Charges ($)", min_value=0.0, value=float(calc_total), step=10.0)
                
            # Submit button
            submit_button = st.form_submit_button("Calculate Churn Probability")
            
        if submit_button:
            # Map SeniorCitizen Yes/No to 1/0 string
            sc_mapped = "1" if senior_citizen == "Yes" else "0"
            
            customer_dict = {
                "gender": gender,
                "SeniorCitizen": sc_mapped,
                "Partner": partner,
                "Dependents": dependents,
                "tenure": tenure,
                "PhoneService": phone_service,
                "MultipleLines": multiple_lines,
                "InternetService": internet_service,
                "OnlineSecurity": online_security,
                "OnlineBackup": online_backup,
                "DeviceProtection": device_protection,
                "TechSupport": tech_support,
                "StreamingTV": streaming_tv,
                "StreamingMovies": streaming_movies,
                "Contract": contract,
                "PaperlessBilling": paperless_billing,
                "PaymentMethod": payment_method,
                "MonthlyCharges": monthly_charges,
                "TotalCharges": total_charges
            }
            
            with st.spinner("Analyzing customer risk profile using SHAP explainer..."):
                res = predict_single_customer(customer_dict)
                
            prob = res["probability"]
            pred = res["prediction"]
            risk = res["risk_level"]
            top_factors = res["top_factors"]
            recs = res["recommendations"]
            
            # Display results
            st.markdown("---")
            st.markdown("### 🔍 Risk Assessment Results")
            
            col_res_l, col_res_r = st.columns([1, 1.5])
            
            with col_res_l:
                # Risk level card
                if risk == "High":
                    st.markdown(f'<div class="risk-high">⚠️ HIGH CHURN RISK: {prob*100:.1f}% Probability</div>', unsafe_allow_html=True)
                elif risk == "Medium":
                    st.markdown(f'<div class="risk-medium">⚡ MEDIUM CHURN RISK: {prob*100:.1f}% Probability</div>', unsafe_allow_html=True)
                else:
                    st.markdown(f'<div class="risk-low">✅ LOW CHURN RISK: {prob*100:.1f}% Probability</div>', unsafe_allow_html=True)
                
                # Visual probability bar
                st.progress(prob)
                
                st.markdown("#### Actionable Retention Strategies")
                for r in recs:
                    st.markdown(f"- 📌 {r}")
                    
            with col_res_r:
                st.markdown("#### Prediction Contribution Factors (SHAP)")
                if not top_factors:
                    st.warning("SHAP explainability details could not be calculated for this prediction.")
                else:
                    # Create custom bar chart for SHAP factors
                    df_shap = pd.DataFrame(top_factors)
                    df_shap = df_shap.sort_values(by="impact", key=abs, ascending=True)
                    
                    colors = ["#e74a3b" if val > 0 else "#4e73df" for val in df_shap["impact"]]
                    
                    fig, ax = plt.subplots(figsize=(6, 4))
                    bars = ax.barh(df_shap["feature"], df_shap["impact"], color=colors)
                    ax.axvline(0, color="gray", linestyle="--", linewidth=0.8)
                    ax.set_xlabel("Contribution to Churn Risk (SHAP Value)")
                    ax.set_title("Local Explainability - Top Contributing Features")
                    
                    # Highlight which way the risk is pushed
                    plt.tight_layout()
                    st.pyplot(fig)
                    st.caption("🔴 Red bars increase churn probability | 🔵 Blue bars decrease churn probability.")

# ----------------- Tab 3: Batch Predictor -----------------
elif app_mode == "Batch Predictor":
    st.markdown("## 📂 Batch Customer Predictions")
    st.markdown("Upload a CSV file containing customer data to perform high-velocity predictions and export the outputs.")
    
    if not check_models_trained():
        st.error("❌ Trained model artifacts not found. Please navigate to the **Retrain Models** tab and run model training first.")
    else:
        uploaded_file = st.file_uploader("Choose a CSV file", type="csv")
        
        if uploaded_file is not None:
            try:
                df_batch = pd.read_csv(uploaded_file)
                st.success("CSV file successfully loaded!")
                
                st.subheader("Data Preview")
                st.dataframe(df_batch.head(5))
                
                if st.button("Run Batch Predictions"):
                    with st.spinner("Processing batch dataset..."):
                        df_pred = predict_batch(df_batch)
                        
                    st.success("Batch predictions successfully completed!")
                    
                    # Metrics from Batch
                    total_rows = len(df_pred)
                    churn_count = (df_pred["Churn_Prediction"] == "Yes").sum()
                    churn_pct = (churn_count / total_rows) * 100
                    
                    col_b1, col_b2, col_b3 = st.columns(3)
                    with col_b1:
                        st.metric("Total Customers Evaluated", f"{total_rows:,}")
                    with col_b2:
                        st.metric("Predicted Churn Cases", f"{churn_count:,}")
                    with col_b3:
                        st.metric("Predicted Churn Rate", f"{churn_pct:.2f}%")
                        
                    st.subheader("Prediction Results Table")
                    st.dataframe(df_pred[["customerID", "Contract", "tenure", "MonthlyCharges", "Churn_Probability", "Churn_Prediction", "Risk_Level"]].head(20))
                    
                    # CSV Download Button
                    csv_data = df_pred.to_csv(index=False).encode('utf-8')
                    st.download_button(
                        label="Download Full Prediction Results (CSV)",
                        data=csv_data,
                        file_name="telco_churn_predictions.csv",
                        mime="text/csv"
                    )
            except Exception as e:
                st.error(f"Error processing CSV file: {e}. Ensure the uploaded CSV matches the Telco dataset structure.")

# ----------------- Tab 4: Model Benchmarks -----------------
elif app_mode == "Model Benchmarks":
    st.markdown("## 📊 Model Evaluation and Comparison")
    st.markdown("Analyze baseline results across several algorithms and see visual validation performance curves of the chosen tuned model.")
    
    if not check_models_trained():
        st.warning("⚠️ Model comparison report and curves not found. Please run the model training from the **Retrain Models** tab first.")
    else:
        if os.path.exists(config.COMPARISON_REPORT_PATH):
            df_comp = pd.read_csv(config.COMPARISON_REPORT_PATH)
            
            st.subheader("Classifier Baseline Performance Comparison")
            st.dataframe(
                df_comp.style.highlight_max(subset=["Accuracy", "Precision", "Recall", "F1", "ROC-AUC"], color="#d4edda")
                         .highlight_min(subset=["Training Time (s)", "Prediction Time (s)"], color="#d4edda")
            )
            st.caption("🟢 Highlighted cells represent the best (maximum for metrics, minimum for run times) score.")
            
            # Show selected best model name
            best_model_name = df_comp.loc[df_comp["F1"].idxmax()]["Model"]
            st.success(f"🏆 Selected Model for Deployment: **{best_model_name}** (based on F1-score optimization).")
        
        # Display performance curves
        st.markdown("---")
        st.subheader("Model Performance Visualizations")
        
        col_curve1, col_curve2 = st.columns(2)
        
        cm_path = os.path.join(config.IMAGES_DIR, "confusion_matrix.png")
        roc_path = os.path.join(config.IMAGES_DIR, "roc_curve.png")
        pr_path = os.path.join(config.IMAGES_DIR, "pr_curve.png")
        
        with col_curve1:
            if os.path.exists(cm_path):
                st.image(cm_path, caption="Confusion Matrix on Test Split", use_container_width=True)
            else:
                st.info("Confusion matrix image not found.")
                
            if os.path.exists(pr_path):
                st.image(pr_path, caption="Precision-Recall Curve on Test Split", use_container_width=True)
            else:
                st.info("PR curve image not found.")
                
        with col_curve2:
            if os.path.exists(roc_path):
                st.image(roc_path, caption="ROC-AUC Curve on Test Split", use_container_width=True)
            else:
                st.info("ROC curve image not found.")

# ----------------- Tab 5: Exploratory Data Analysis -----------------
elif app_mode == "Exploratory Data Analysis":
    st.markdown("## 📊 Exploratory Data Analysis Dashboard")
    st.markdown("Visualizations detailing correlations, target class distributions, and service features relating to churn.")
    
    if not os.path.exists(config.DATA_PATH):
        st.warning("⚠️ Dataset not found. Please navigate to the **Retrain Models** tab to fetch raw data first.")
    else:
        df = pd.read_csv(config.DATA_PATH)
        df_clean = clean_raw_data(df)
        
        col_eda1, col_eda2 = st.columns(2)
        
        with col_eda1:
            st.markdown("#### Target Distribution")
            fig, ax = plt.subplots(figsize=(6, 4.5))
            df["Churn"].value_counts().plot(kind="pie", autopct="%1.1f%%", colors=["#4e73df", "#e74a3b"], ax=ax)
            ax.set_ylabel("")
            ax.set_title("Customer Churn Breakdown")
            plt.tight_layout()
            st.pyplot(fig)
            st.caption("Business Insight: Class imbalance exists, with ~26% of customers churning. Models must be trained to handle this balance.")
            
            st.markdown("#### Tenure Distribution vs Churn")
            fig, ax = plt.subplots(figsize=(6, 4.5))
            sns.histplot(data=df, x="tenure", hue="Churn", multiple="stack", palette=["#4e73df", "#e74a3b"], kde=True, ax=ax)
            ax.set_title("Distribution of Customer Tenure (Months)")
            ax.set_xlabel("Tenure (Months)")
            plt.tight_layout()
            st.pyplot(fig)
            st.caption("Business Insight: Customers are highly vulnerable to churn in their first 12 months. Early retention strategies are critical.")
            
        with col_eda2:
            st.markdown("#### Monthly Charges vs Churn")
            fig, ax = plt.subplots(figsize=(6, 4.5))
            sns.kdeplot(data=df, x="MonthlyCharges", hue="Churn", fill=True, palette=["#4e73df", "#e74a3b"], alpha=0.5, ax=ax)
            ax.set_title("Monthly Charges Distribution (KDE)")
            ax.set_xlabel("Monthly Charges ($)")
            plt.tight_layout()
            st.pyplot(fig)
            st.caption("Business Insight: Churned customers show higher density in monthly charges above $70. Pricing models trigger risk.")
            
            st.markdown("#### Churn by Payment Method")
            fig, ax = plt.subplots(figsize=(6, 4.5))
            sns.countplot(data=df, y="PaymentMethod", hue="Churn", palette=["#4e73df", "#e74a3b"], ax=ax)
            ax.set_title("Churn Distribution across Payment Methods")
            ax.set_xlabel("Count")
            ax.set_ylabel("Payment Method")
            plt.tight_layout()
            st.pyplot(fig)
            st.caption("Business Insight: Electronic check payment method has a massive churn rate. Auto-pay transfers will reduce structural churn.")

# ----------------- Tab 6: Retrain Models -----------------
elif app_mode == "Retrain Models":
    st.markdown("## ⚙️ Retrain System Models")
    st.markdown("Run the model training pipeline, benchmark classifiers, tune parameters, and rebuild predictive artifacts on-demand.")
    
    st.info(
        "Clicking **Start Model Training** will execute `train.py` in the workspace root. "
        "It downloads the raw dataset, runs clean-up, compares Logistic Regression, Random Forest, SVM, KNN, XGBoost, etc., "
        "runs GridSearchCV hyperparameter optimization on the best-selected classifier, and saves deployment artifacts."
    )
    
    if st.button("Start Model Training", type="primary"):
        st.subheader("System Outputs & Logs")
        log_area = st.empty()
        
        logs = []
        for log_line in run_training_subprocess():
            logs.append(log_line)
            log_area.text("".join(logs[-30:])) # Show last 30 lines
            
        st.success("🎉 Model training and evaluation pipeline completed successfully!")
        st.balloons()
