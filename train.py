import os
import time
import urllib.request
import pandas as pd
import numpy as np
import joblib

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix, classification_report
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from xgboost import XGBClassifier
import matplotlib.pyplot as plt
import seaborn as sns

# Import config and custom preprocessing
import config
from preprocessing import clean_raw_data, CustomerFeatureTransformer

def download_dataset():
    """Downloads the IBM Telco Customer Churn CSV dataset if not exists."""
    if not os.path.exists(config.DATA_PATH):
        print(f"Dataset not found at {config.DATA_PATH}. Downloading from official source...")
        try:
            urllib.request.urlretrieve(config.DATASET_URL, config.DATA_PATH)
            print("Download complete.")
        except Exception as e:
            print(f"Error downloading dataset: {e}")
            raise e
    else:
        print("Dataset already exists.")

def run_model_comparison(X_train, y_train, X_test, y_test):
    """Trains and compares multiple machine learning models."""
    models = {
        "Logistic Regression": LogisticRegression(random_state=config.RANDOM_STATE, max_iter=1000, class_weight='balanced'),
        "Decision Tree": DecisionTreeClassifier(random_state=config.RANDOM_STATE, class_weight='balanced'),
        "Random Forest": RandomForestClassifier(random_state=config.RANDOM_STATE, class_weight='balanced'),
        "KNN": KNeighborsClassifier(),
        "SVM": SVC(random_state=config.RANDOM_STATE, probability=True, class_weight='balanced'),
        "Gradient Boosting": GradientBoostingClassifier(random_state=config.RANDOM_STATE),
        "XGBoost": XGBClassifier(random_state=config.RANDOM_STATE, eval_metric='logloss')
    }
    
    results = []
    trained_models = {}
    
    print("\n--- Model Comparison ---")
    for name, model in models.items():
        # Track training time
        start_train = time.time()
        model.fit(X_train, y_train)
        train_time = time.time() - start_train
        
        # Track prediction time
        start_pred = time.time()
        y_pred = model.predict(X_test)
        pred_time = time.time() - start_pred
        
        # Probabilities for ROC-AUC
        if hasattr(model, "predict_proba"):
            y_prob = model.predict_proba(X_test)[:, 1]
        elif hasattr(model, "decision_function"):
            y_prob = model.decision_function(X_test)
        else:
            y_prob = y_pred
            
        # Calculate metrics
        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred, zero_division=0)
        rec = recall_score(y_test, y_pred, zero_division=0)
        f1 = f1_score(y_test, y_pred, zero_division=0)
        roc_auc = roc_auc_score(y_test, y_prob)
        
        print(f"{name:20} | F1: {f1:.4f} | Recall: {rec:.4f} | Accuracy: {acc:.4f} | AUC: {roc_auc:.4f}")
        
        results.append({
            "Model": name,
            "Accuracy": acc,
            "Precision": prec,
            "Recall": rec,
            "F1": f1,
            "ROC-AUC": roc_auc,
            "Training Time (s)": train_time,
            "Prediction Time (s)": pred_time
        })
        trained_models[name] = model
        
    df_results = pd.DataFrame(results)
    df_results.to_csv(config.COMPARISON_REPORT_PATH, index=False)
    print(f"\nModel comparison report saved to {config.COMPARISON_REPORT_PATH}")
    return df_results, trained_models

def tune_hyperparameters(model_name, X_train, y_train):
    """Performs hyperparameter tuning for the selected model type."""
    print(f"\n--- Hyperparameter Tuning for {model_name} ---")
    
    grids = {
        "Logistic Regression": {
            "C": [0.01, 0.1, 1.0, 10.0],
            "solver": ["liblinear", "lbfgs"]
        },
        "Decision Tree": {
            "max_depth": [3, 5, 10, None],
            "min_samples_split": [2, 5, 10]
        },
        "Random Forest": {
            "n_estimators": [50, 100, 200],
            "max_depth": [5, 10, None],
            "min_samples_split": [2, 5, 10]
        },
        "KNN": {
            "n_neighbors": [3, 5, 7, 9],
            "weights": ["uniform", "distance"]
        },
        "SVM": {
            "C": [0.1, 1.0, 10.0],
            "kernel": ["rbf", "linear"]
        },
        "Gradient Boosting": {
            "n_estimators": [50, 100, 150],
            "learning_rate": [0.01, 0.1, 0.2],
            "max_depth": [3, 4, 5]
        },
        "XGBoost": {
            "n_estimators": [50, 100, 150],
            "learning_rate": [0.01, 0.1, 0.2],
            "max_depth": [3, 4, 5]
        }
    }
    
    base_models = {
        "Logistic Regression": LogisticRegression(random_state=config.RANDOM_STATE, max_iter=1000, class_weight='balanced'),
        "Decision Tree": DecisionTreeClassifier(random_state=config.RANDOM_STATE, class_weight='balanced'),
        "Random Forest": RandomForestClassifier(random_state=config.RANDOM_STATE, class_weight='balanced'),
        "KNN": KNeighborsClassifier(),
        "SVM": SVC(random_state=config.RANDOM_STATE, probability=True, class_weight='balanced'),
        "Gradient Boosting": GradientBoostingClassifier(random_state=config.RANDOM_STATE),
        "XGBoost": XGBClassifier(random_state=config.RANDOM_STATE, eval_metric='logloss')
    }
    
    grid = grids[model_name]
    base_model = base_models[model_name]
    
    # We optimize for F1-score because of class imbalance
    grid_search = GridSearchCV(
        estimator=base_model,
        param_grid=grid,
        scoring="f1",
        cv=5,
        n_jobs=-1,
        verbose=1
    )
    
    grid_search.fit(X_train, y_train)
    print(f"Best parameters: {grid_search.best_params_}")
    print(f"Best cross-validation F1-score: {grid_search.best_score_:.4f}")
    
    return grid_search.best_estimator_, grid_search.best_params_

def save_plots(model, X_test, y_test):
    """Generates and saves model evaluation plots."""
    # 1. Confusion Matrix Plot
    y_pred = model.predict(X_test)
    cm = confusion_matrix(y_test, y_pred)
    
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False,
                xticklabels=["No Churn", "Churn"], yticklabels=["No Churn", "Churn"])
    plt.title("Confusion Matrix")
    plt.ylabel("True Label")
    plt.xlabel("Predicted Label")
    plt.tight_layout()
    cm_path = os.path.join(config.IMAGES_DIR, "confusion_matrix.png")
    plt.savefig(cm_path, dpi=150)
    plt.close()
    
    # 2. ROC Curve Plot
    if hasattr(model, "predict_proba"):
        y_prob = model.predict_proba(X_test)[:, 1]
        from sklearn.metrics import roc_curve, precision_recall_curve
        fpr, tpr, _ = roc_curve(y_test, y_prob)
        auc_score = roc_auc_score(y_test, y_prob)
        
        plt.figure(figsize=(6, 5))
        plt.plot(fpr, tpr, color="darkorange", lw=2, label=f"ROC curve (area = {auc_score:.2f})")
        plt.plot([0, 1], [0, 1], color="navy", lw=2, linestyle="--")
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel("False Positive Rate")
        plt.ylabel("True Positive Rate")
        plt.title("Receiver Operating Characteristic (ROC)")
        plt.legend(loc="lower right")
        plt.tight_layout()
        roc_path = os.path.join(config.IMAGES_DIR, "roc_curve.png")
        plt.savefig(roc_path, dpi=150)
        plt.close()
        
        # 3. Precision-Recall Curve Plot
        precision, recall, _ = precision_recall_curve(y_test, y_prob)
        plt.figure(figsize=(6, 5))
        plt.plot(recall, precision, color="blue", lw=2, label="Precision-Recall Curve")
        plt.xlabel("Recall")
        plt.ylabel("Precision")
        plt.title("Precision-Recall Curve")
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.tight_layout()
        pr_path = os.path.join(config.IMAGES_DIR, "pr_curve.png")
        plt.savefig(pr_path, dpi=150)
        plt.close()

def main():
    print("Starting Churn System pipeline...")
    
    # Step 1: Download dataset
    download_dataset()
    
    # Step 2: Load and clean raw data
    raw_df = pd.read_csv(config.DATA_PATH)
    print(f"Raw dataset shape: {raw_df.shape}")
    
    cleaned_df = clean_raw_data(raw_df)
    print(f"Cleaned dataset shape: {cleaned_df.shape}")
    
    # Step 3: Split features and labels
    X = cleaned_df.drop(columns=[config.TARGET_COL])
    y = cleaned_df[config.TARGET_COL]
    
    # Split 80% train / 20% test, stratified by y
    X_train_raw, X_test_raw, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=config.RANDOM_STATE, stratify=y
    )
    
    # Step 4: Fit Custom Feature Transformer
    preprocessor = CustomerFeatureTransformer()
    print("Fitting preprocessor pipeline on training data...")
    X_train = preprocessor.fit_transform(X_train_raw)
    X_test = preprocessor.transform(X_test_raw)
    
    print(f"Transformed training features shape: {X_train.shape}")
    print(f"Transformed test features shape: {X_test.shape}")
    
    # Step 5: Model comparison
    comparison_results, trained_models = run_model_comparison(X_train, y_train, X_test, y_test)
    
    # Step 6: Select the best model (using F1-score as the primary selection metric)
    best_row = comparison_results.loc[comparison_results["F1"].idxmax()]
    best_model_name = best_row["Model"]
    print(f"\n>>> Best performing baseline model (based on F1): {best_model_name} (F1: {best_row['F1']:.4f})")
    
    # Step 7: Hyperparameter Tuning
    best_tuned_model, best_params = tune_hyperparameters(best_model_name, X_train, y_train)
    
    # Evaluate tuned model
    y_pred = best_tuned_model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    print(f"\nTuned {best_model_name} Test Accuracy: {acc:.4f} | Test F1: {f1:.4f}")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))
    
    # Step 8: Save final preprocessor and model
    joblib.dump(preprocessor, config.PREPROCESSOR_PATH)
    joblib.dump(best_tuned_model, config.BEST_MODEL_PATH)
    print(f"Saved preprocessor to {config.PREPROCESSOR_PATH}")
    print(f"Saved best tuned model ({best_model_name}) to {config.BEST_MODEL_PATH}")
    
    # Step 9: Save evaluation plots
    save_plots(best_tuned_model, X_test, y_test)
    print("Saved confusion matrix and performance curves to 'images/' folder.")
    print("Pipeline runs successfully.")

if __name__ == "__main__":
    main()
