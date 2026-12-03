import pandas as pd
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
import sys
from pathlib import Path
import warnings

warnings.filterwarnings("ignore")

# ---------------------------------------------------------
# Prediction-only mode: no true labels (STARR) are available,
# so only predicted probabilities are saved. No ROC/PR curves,
# thresholds, plots, confusion matrix or classification reports
# are produced.
#
# Usage: python CNN_pred.py <test_file> <output_dir> <model_file>
# ---------------------------------------------------------


class DeepSTARR(nn.Module):
    def __init__(self, num_filters, kernel_size, dropout_rate, num_conv_layers, num_fc_layers):
        super(DeepSTARR, self).__init__()
        layers = []
        in_channels = 1

        # Add convolutional layers
        for _ in range(num_conv_layers):
            layers.append(nn.Conv2d(in_channels, num_filters, kernel_size=(kernel_size, 1), stride=(1, 1), padding=(1, 0)))
            layers.append(nn.ReLU())
            layers.append(nn.MaxPool2d(kernel_size=(2, 1), stride=(2, 1)))
            in_channels = num_filters

        self.conv_layers = nn.Sequential(*layers)

        # Calculate the output size after conv and pooling layers
        conv_output_size = num_features
        for _ in range(num_conv_layers):
            conv_output_size = (conv_output_size + 2 * 1 - kernel_size) // 1 + 1  # After conv
            conv_output_size = (conv_output_size - 2) // 2 + 1  # After pool
        self.fc_input_dim = num_filters * conv_output_size * 1  # Calculate fc input dim

        # Add fully connected layers
        fc_layers = []
        for _ in range(num_fc_layers - 1):
            fc_layers.append(nn.Linear(self.fc_input_dim if len(fc_layers) == 0 else 256, 256))
            fc_layers.append(nn.ReLU())
            fc_layers.append(nn.Dropout(dropout_rate))

        fc_layers.append(nn.Linear(256, 1))
        self.fc_layers = nn.Sequential(*fc_layers)

    def forward(self, x):
        x = self.conv_layers(x)
        x = x.view(x.size(0), -1)  # Flatten the tensor
        x = self.fc_layers(x)
        # NOTE: this already applies the sigmoid, so the model's output is a
        # probability in [0, 1]. Do NOT apply torch.sigmoid() again downstream.
        return torch.sigmoid(x)


print("CNN model running... ")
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

# Drop the same _is_nan columns as during training
drop_columns = ['ATAC_is_nan', 'CHG_is_nan', 'CHH_is_nan', 'CpG_is_nan']
if list(X_test_filled.columns) == drop_columns:
    X_test_filled = X_test_filled.drop(columns=drop_columns)
else:
    drop_columns = ['ATAC_is_nan']
    X_test_filled = X_test_filled.drop(columns=drop_columns, errors='ignore')

# Reshape data for CNN
num_features = X_test_filled.shape[1]
X_test_reshaped = X_test_filled.values.reshape(-1, 1, num_features, 1)

# Convert data to PyTorch tensors (features only, no labels)
X_test_tensor = torch.tensor(X_test_reshaped, dtype=torch.float32)
test_loader = DataLoader(TensorDataset(X_test_tensor), batch_size=32, shuffle=False)

# Load the trained model
model_path = output_dir / model_file
model_checkpoint = torch.load(model_path)
best_model = DeepSTARR(
    num_filters=model_checkpoint['best_params']['num_filters'],
    kernel_size=model_checkpoint['best_params']['kernel_size'],
    dropout_rate=model_checkpoint['best_params']['dropout_rate'],
    num_conv_layers=model_checkpoint['best_params']['num_conv_layers'],
    num_fc_layers=model_checkpoint['best_params']['num_fc_layers']
)
best_model.load_state_dict(model_checkpoint['model_state_dict'])
print("CNN model loaded successfully!")


def save_predictions_only(model, loader, original_data):
    """
            Saves seqnames, start, end and predicted probabilities
            for the positive class (no true labels needed).
    """
    model.eval()
    y_prob = []
    with torch.no_grad():
        for (inputs,) in loader:
            # outputs are already sigmoid probabilities; view(-1) keeps
            # a 1-D array even when the last batch has a single row
            outputs = model(inputs).view(-1)
            y_prob.extend(outputs.cpu().numpy())

    pred_data = original_data[['seqnames', 'start', 'end']].copy()
    pred_data['Probabilities'] = np.array(y_prob)

    pred_data_path = output_dir / "CNN_unseen_data_predictions.csv"
    pred_data.to_csv(pred_data_path, index=False)
    print(f"Predictions file saved: {pred_data_path}")


save_predictions_only(best_model, test_loader, test_data)
