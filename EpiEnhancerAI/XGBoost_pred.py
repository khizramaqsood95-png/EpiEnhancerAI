import pandas as pd
import sys
from pathlib import Path
from joblib import load
import warnings

warnings.filterwarnings("ignore")

# ---------------------------------------------------------
# Prediction-only mode: no true labels (STARR) are available,
# so only predicted probabilities are saved. No ROC/PR curves,
# thresholds, plots or classification reports are produced.
#
# Usage: python XGBoost_pred.py <test_file> <output_dir> <model_file>
# ---------------------------------------------------------

print("full feature set model running... ")
test_file = sys.argv[1]
output_dir = Path(sys.argv[2]).expanduser().resolve()
output_dir.mkdir(parents=True, exist_ok=True)
model_file = sys.argv[3]

test_data = pd.read_csv(test_file)

# Drop the label column if it happens to be present so the features match training
X_test = test_data.drop(columns=['STARR'], errors='ignore')

# Drop the specified columns
columns_to_drop = ['seqnames', 'start', 'end', 'width', 'strand']
X_test_dropped = X_test.drop(columns=columns_to_drop)

# Fill NaN values with mean and dummy variable encoding (binary encoding)
X_test_nan_mean = X_test_dropped.fillna(X_test_dropped.mean())

# Creating dummy columns
df_test_nan = X_test_dropped.isna().astype(int)

# Concatenate dummy columns
X_test_filled = pd.concat([X_test_nan_mean, df_test_nan.add_suffix('_is_nan')], axis=1)

# Load the trained model
model_path = output_dir / model_file
best_xgb_model = load(model_path)

# ---------------------------------------------------------
# Align features with what the model was trained on
# (same names, same order; extra columns such as ATAC_is_nan are dropped)
# ---------------------------------------------------------
expected = getattr(best_xgb_model, 'feature_names_in_', None)

if expected is not None:
    expected = list(expected)

    # Accept either ATAC column name and map it to the one the model expects
    atac_aliases = ['ATAC', 'ATAC_signalValues', 'ATAC_scores']
    for name in atac_aliases:
        if name in expected and name not in X_test_filled.columns:
            for alt in atac_aliases:
                if alt in X_test_filled.columns:
                    X_test_filled = X_test_filled.rename(columns={alt: name})
                    break

    missing = [c for c in expected if c not in X_test_filled.columns]
    if missing:
        sys.exit(
            "ERROR: input data is missing features the model was trained on:\n  "
            + ", ".join(missing)
            + "\nModel expects (in order):\n  " + ", ".join(expected)
            + "\nInput has:\n  " + ", ".join(X_test_filled.columns)
        )

    X_test_filled = X_test_filled[expected]
else:
    # Model has no stored feature names: fall back to the original column dropping
    drop_columns = ['ATAC_is_nan', 'CHG_is_nan', 'CHH_is_nan', 'CpG_is_nan']
    if list(X_test_filled.columns) == drop_columns:
        X_test_filled = X_test_filled.drop(columns=drop_columns)
    else:
        X_test_filled = X_test_filled.drop(columns=['ATAC_is_nan'], errors='ignore')


def save_predictions_only(model, X, original_data):
    """
            Saves seqnames, start, end and predicted probabilities
            for the positive class (no true labels needed).
    """
    y_prob = model.predict_proba(X)[:, 1]

    pred_data = original_data[['seqnames', 'start', 'end']].copy()
    pred_data['Probabilities'] = y_prob

    pred_data_path = output_dir / "XGBoost_unseen_data_predictions.csv"
    pred_data.to_csv(pred_data_path, index=False)
    print(f"Predictions file saved: {pred_data_path}")


save_predictions_only(best_xgb_model, X_test_filled, test_data)
