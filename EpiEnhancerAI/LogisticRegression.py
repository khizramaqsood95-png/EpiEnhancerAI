import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, classification_report, roc_curve, roc_auc_score,
                             precision_recall_curve, average_precision_score, auc)
from sklearn.model_selection import train_test_split, RandomizedSearchCV
from joblib import dump
import matplotlib.pyplot as plt
from scipy.stats import uniform
import sys, os
from pathlib import Path
from joblib import load
import warnings


warnings.filterwarnings("ignore")

# Load training data
Training = sys.argv[1]

if str(Training) == 'True':
    print("full feature set model running... ")
    train_file = sys.argv[2]
    test_file = sys.argv[3]
    output_dir = Path(sys.argv[4]).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    train_data = pd.read_csv(train_file)
    test_data = pd.read_csv(test_file)

    # Separate features and the target variable
    X_train = train_data.drop('STARR', axis=1)
    y_train = train_data['STARR']
    X_test = test_data.drop('STARR', axis=1)
    y_test = test_data['STARR']
    # Drop the specified columns
    columns_to_drop = ['seqnames', 'start', 'end', 'width', 'strand']
    X_train_dropped = X_train.drop(columns=columns_to_drop)
    X_test_dropped = X_test.drop(columns=columns_to_drop)
        

    # Fill NaN values with mean and dumy variable encoding (binary encoding) in the datasets
    X_train_nan_mean = X_train_dropped.fillna(X_train_dropped.mean())
    X_test_nan_mean = X_test_dropped.fillna(X_test_dropped.mean())

    #creating dumy coulmns
    df_train_nan = X_train_dropped.isna().astype(int)
    df_test_nan = X_test_dropped.isna().astype(int)

    #cancatenate dumy coulmns
    X_train_filled = pd.concat([X_train_nan_mean, df_train_nan.add_suffix('_is_nan')], axis=1)
    X_test_filled = pd.concat([X_test_nan_mean, df_test_nan.add_suffix('_is_nan')], axis=1)

    
    drop_columns =['ATAC_is_nan', 'CHG_is_nan', 'CHH_is_nan', 'CpG_is_nan']
    if list(X_train_filled.columns) == drop_columns:
        X_train_filled = X_train_filled.drop(columns=drop_columns)
        X_test_filled = X_test_filled.drop(columns=drop_columns)
    else:
        drop_columns =['ATAC_is_nan']
        X_train_filled = X_train_filled.drop(columns=drop_columns)
        X_test_filled = X_test_filled.drop(columns=drop_columns)

        
    X_train_balanced = X_train_filled
    y_train_balanced = y_train

    # -----------------------------------------------------
    # 80-20 Train-Validation Split
    # -----------------------------------------------------
    X_train_balanced, X_val, y_train_balanced, y_val = train_test_split(
        X_train_balanced,
        y_train_balanced,
        test_size=0.20,
        random_state=42,
        stratify=y_train_balanced
    )
    
    print("here in the training section")
    # Define the parameter grid for RandomizedSearchCV
    param_dist = {
                'C': uniform(0.01, 10),  # Adjusted range for regularization strength
                'penalty': ['l1', 'l2', 'elasticnet'],  # Penalty types
                'solver': ['saga'],  # Solver to handle L1 and elasticnet
                'l1_ratio': uniform(0, 1)  # For elasticnet
    }

    # Initialize the Logistic Regression model
    logreg_model = LogisticRegression(random_state=42, max_iter=1000)
    # Initialize RandomizedSearchCV
    random_search = RandomizedSearchCV(estimator=logreg_model, param_distributions=param_dist, n_iter=100, cv=3, n_jobs=1, verbose=10, scoring='roc_auc')
    # Fit RandomizedSearchCV to the training data
    random_search.fit(X_train_balanced, y_train_balanced)
    # Best model from RandomizedSearchCV
    best_logreg_model = random_search.best_estimator_
    #print(f"Best parameters found: {random_search.best_params_}")
    # Save the best model
    dump(best_logreg_model, output_dir / 'logistic_regression_model.joblib')
    print(f"BBest Logistic Regression model saved successfully to {output_dir / 'xgboost_model.joblib'}!")
    

    # -----------------------------------------------------
    # Training Performance
    # -----------------------------------------------------
    y_train_prob = best_logreg_model.predict_proba(X_train_balanced)[:, 1]
    train_auc = roc_auc_score(y_train_balanced, y_train_prob)

    print(f"Training ROC-AUC: {train_auc:.4f}")

    # -----------------------------------------------------
    # Validation Performance
    # -----------------------------------------------------
    y_val_prob = best_logreg_model.predict_proba(X_val)[:, 1]
    val_auc = roc_auc_score(y_val, y_val_prob)

    print(f"Validation ROC-AUC: {val_auc:.4f}")



def save_roc_curve_data_with_predictions(model, X, y, original_data, filename):
    """
            Computes and saves the ROC curve data and predictions for a given model and dataset.

            Parameters:
            - model: Trained model to be evaluated.
            - X: Feature matrix.
            - y: True labels.
            - original_data: Original dataframe containing 'chr', 'start', and 'end' columns.
            - filename: Base filename for saving the outputs.

            Outputs:
            - Saves ROC curve data to a CSV file.
            - Saves prediction data to a CSV file.
    """
    # Predict probabilities for the positive class
    y_prob = model.predict_proba(X)[:, 1]

    # Compute False Positive Rate (FPR), True Positive Rate (TPR), and thresholds
    fpr, tpr, thresholds = roc_curve(y, y_prob)

    # Compute the Area Under the ROC Curve (AUC)
    roc_auc = roc_auc_score(y, y_prob)

    # Create a DataFrame to save the ROC curve data
    roc_data = pd.DataFrame({
                'False Positive Rate': fpr,
                'True Positive Rate': tpr,
                'Thresholds': thresholds
    })

    # Create a DataFrame to save the predictions
    pred_data = original_data[['seqnames', 'start', 'end']].copy()
    pred_data['Actual'] = y
    pred_data['Probabilities'] = y_prob

    # Ensure pred_data only contains the specified columns
    pred_data = pred_data[['seqnames', 'start', 'end', 'Actual', 'Probabilities']]

    # Save the ROC curve data
    roc_data_path = output_dir / "LogReg_data_roc.csv"
    roc_data.to_csv(roc_data_path, index=False)
    print("ROC AUC: {roc_auc:.2f} saved")

    # Save the prediction data
    pred_data_path = output_dir / "LogReg_data_predictions.csv"
    pred_data.to_csv(pred_data_path, index=False)
            
    print("Predictions file saved")

    y_true = y
    y_score = y_prob

    # ---- ROC / Youden's J  ---------------
    fpr, tpr, roc_thresholds = roc_curve(y_true, y_score)

    J = tpr - fpr
    pos = np.argmax(J)                 
    best_thresh_ROC = roc_thresholds[pos]

    # ---- F-score maximization  -----
    precision, recall, pr_thresholds = precision_recall_curve(y_true, y_score)

    
    with np.errstate(divide="ignore", invalid="ignore"):
        fscore = 2 * precision * recall / (precision + recall)
    fscore = fscore[:-1]  

    max_fscore = np.nanmax(fscore)
    pos = np.nanargmax(fscore)         
    best_thresh_PR = pr_thresholds[pos]

    avg_thresh = (best_thresh_ROC + best_thresh_PR) / 2
    
    results = pd.DataFrame({
        "Threshold_ROC": [best_thresh_ROC],
        "Threshold_precision": [best_thresh_PR],
        "Average_ROC_precision": [avg_thresh],
    })

    results_csv_path = output_dir / "LogReg_data_prediction_threshold.csv"
    results.to_csv(results_csv_path, index=False)

    return thresholds

# Compute and save ROC curve data for the best Logistic Regression model on test data
save_roc_curve_data_with_predictions(best_logreg_model, X_test_filled, y_test, test_data,'roc_curve_log_reg_test.csv')
# Plot the ROC curve for the test data
y_prob_test = best_logreg_model.predict_proba(X_test_filled)[:, 1]
fpr_test, tpr_test, thresholds_test = roc_curve(y_test, y_prob_test)
roc_auc_test = roc_auc_score(y_test, y_prob_test)

plt.figure()
plt.plot(fpr_test, tpr_test, color='darkorange', lw=2, label=f'Test ROC curve (area = {roc_auc_test:.2f})')
plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
plt.xlim([0.0, 1.0])
plt.ylim([0.0, 1.05])
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('Receiver Operating Characteristic (ROC) Curve - Test Data')
plt.legend(loc='lower right')
roc_plot_path = output_dir / "LogisticRegression_ROC.png"
plt.savefig(roc_plot_path)

# Find the optimal threshold using Youden's J statistic
youden_index = tpr_test - fpr_test
optimal_idx = np.argmax(youden_index)
optimal_threshold = thresholds_test[optimal_idx]
print(f'Optimal Threshold: {optimal_threshold:.2f}')
# Apply the optimal threshold to make new class predictions
y_pred_optimal = (y_prob_test >= optimal_threshold).astype(int)
# Evaluate the model on the holdout (test) data with the optimal threshold
accuracy_optimal = accuracy_score(y_test, y_pred_optimal)
print(f'Accuracy of the Logistic Regression model on holdout data with optimal threshold: {accuracy_optimal:.2f}')

#Generate and print the classification report on the holdout (test) data with the optimal threshold
report_optimal = classification_report(y_test, y_pred_optimal, target_names=['0', '1'], digits=2,output_dict=True)
print("Classification Report on holdout data with optimal threshold:")
print(report_optimal)
# Convert to DataFrame
report_df = pd.DataFrame(report_optimal).transpose()

# Save to CSV inside output_dir
report_csv_path = output_dir / "LogReg_classification_report_optimal.csv"
report_df.to_csv(report_csv_path)


# -----------------------------------------------------
# AUCPR (Area Under the Precision-Recall Curve)
# -----------------------------------------------------
# Calculate both Average Precision and trapezoidal PR-AUC on the test set.
precision_test, recall_test, pr_thresholds_test = precision_recall_curve(
    y_test, y_prob_test
)
aucpr_average_precision = average_precision_score(y_test, y_prob_test)
aucpr_trapezoidal = auc(recall_test, precision_test)

print(f"AUCPR (Average Precision): {aucpr_average_precision:.4f}")
print(f"AUCPR (trapezoidal PR-AUC): {aucpr_trapezoidal:.4f}")

aucpr_results = pd.DataFrame({
    "AUCPR_average_precision_score": [aucpr_average_precision],
    "AUCPR_trapezoidal": [aucpr_trapezoidal],
})
aucpr_csv_path = output_dir / "LogReg_data_prediction_AUCPR.csv"
aucpr_results.to_csv(aucpr_csv_path, index=False)
print(f"AUCPR results saved to {aucpr_csv_path}")

# Save precision-recall curve coordinates for later plotting/comparison.
# sklearn returns one fewer threshold than precision/recall values.
pr_curve_df = pd.DataFrame({
    "Precision": precision_test,
    "Recall": recall_test,
    "Threshold": np.append(pr_thresholds_test, np.nan),
})
pr_curve_csv_path = output_dir / "LogReg_data_pr_curve.csv"
pr_curve_df.to_csv(pr_curve_csv_path, index=False)
print(f"Precision-recall curve saved to {pr_curve_csv_path}")
