from pytorch_impl import Model
import pandas as pd
import torch
import json
import os

# Read layer configuration from JSON file
hidden_layer_sizes = None
config_file = 'layer_config.json'
if os.path.exists(config_file):
    try:
        with open(config_file, 'r') as f:
            config = json.load(f)
            if 'hidden_layer_sizes' in config and config['hidden_layer_sizes']:
                # Convert string keys to integers
                hidden_layer_sizes = {int(k): v for k, v in config['hidden_layer_sizes'].items()}
    except (json.JSONDecodeError, KeyError, ValueError) as e:
        print(f"Warning: Could not read {config_file}: {e}. Using default layer sizes.")
        hidden_layer_sizes = None

# Check for GPU availability
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")

# Create model and move to GPU if available
# Set weights_file=None to train from scratch, or provide path to load existing weights
model = Model(num_layers=5, hidden_layer_sizes=hidden_layer_sizes, weights_file="pytorch_params.pth")
model = model.to(device)

# Load and prepare data
data = pd.read_csv('train.csv')
data = torch.tensor(data.values, dtype=torch.float32)
m, n = data.shape

# Shuffle data before splitting
indices = torch.randperm(m)
data = data[indices]

# Split into dev and training sets
data_dev = data[0:1000].T
Y_dev = data_dev[0].long()  # Convert to long for CrossEntropyLoss
X_dev = data_dev[1:n].T
X_dev = X_dev / 255.0

data_train = data[1000:m].T
Y_train = data_train[0].long()  # Convert to long for CrossEntropyLoss
X_train = data_train[1:n].T
X_train = X_train / 255.0

# Move data to GPU if available
X_train = X_train.to(device)
Y_train = Y_train.to(device)
X_dev = X_dev.to(device)
Y_dev = Y_dev.to(device)

# Train the model
model.train_model(X_train, Y_train, alpha=0.1, iterations=2000, print_every=2000)

# Test the model
model.test(X_dev, Y_dev)

# Save the model
model.save_params('pytorch_params.pth')


