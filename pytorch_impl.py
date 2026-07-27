import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from tqdm import tqdm


class Model(nn.Module):
    def __init__(self, num_layers, hidden_layer_sizes=None, weights_file=None, input_size=784, output_size=10):
        super(Model, self).__init__()
        self.input_size = input_size
        self.output_size = output_size
        self.num_layers = num_layers
        
        # Build layers
        self.layers = nn.ModuleList()
        
        # Initialize with default sizes (10 neurons per hidden layer)
        layer_sizes = [10] * num_layers
        
        # Modify layer sizes based on hidden_layer_sizes dict if provided
        if hidden_layer_sizes is not None:
            self._validate_layer_indices(hidden_layer_sizes, num_layers)
            for layer_idx, new_size in hidden_layer_sizes.items():
                if 1 <= layer_idx < num_layers:
                    layer_sizes[layer_idx - 1] = new_size  # Adjust for 0-indexed list
        
        # Build input layer
        self.layers.append(nn.Linear(input_size, layer_sizes[0]))
        
        # Build hidden layers
        for i in range(num_layers - 1):
            self.layers.append(nn.Linear(layer_sizes[i], layer_sizes[i + 1]))
        
        # Build output layer
        self.layers.append(nn.Linear(layer_sizes[-1], output_size))
        
        if weights_file is None:
            # Initialize weights
            self._initialize_weights()
            
            # Validate architecture
            self._validate_architecture()
            
            print("Weights initialized")
        else:
            # Load from file (architecture must be built first)
            try:
                state_dict = torch.load(weights_file, map_location='cpu')
                self.load_state_dict(state_dict, strict=False)
                print("Weights loaded from file")
            except Exception as e:
                print(f"Warning: Could not load weights from {weights_file}: {e}")
                print("Initializing weights instead...")
                self._initialize_weights()
                self._validate_architecture()
                print("Weights initialized")
    
    def _validate_layer_indices(self, hidden_layer_sizes, num_layers):
        """Validate that hidden_layer_sizes dict only references valid hidden layer indices."""
        errors = []
        valid_range = list(range(1, num_layers)) if num_layers > 1 else []
        
        for layer_idx in hidden_layer_sizes.keys():
            if layer_idx == 0:
                errors.append(f"Layer 0 (input layer) cannot be modified")
            elif layer_idx == num_layers:
                errors.append(f"Layer {num_layers} (output layer) cannot be modified")
            elif layer_idx < 0:
                errors.append(f"Layer {layer_idx} is invalid (negative index)")
            elif layer_idx >= num_layers + 1:
                errors.append(f"Layer {layer_idx} is invalid (network only has layers 0-{num_layers})")
        
        if errors:
            error_msg = "Invalid layer indices in hidden_layer_sizes:\n" + "\n".join(f"  - {e}" for e in errors)
            if valid_range:
                error_msg += f"\nValid layer indices for num_layers={num_layers} are: {valid_range}"
            else:
                error_msg += f"\nNo valid hidden layers for num_layers={num_layers} (must be > 1)"
            raise ValueError(error_msg)
    
    def _initialize_weights(self):
        """Initialize weights with values between -0.5 and 0.5 (matching original implementation)."""
        for layer in self.layers:
            nn.init.uniform_(layer.weight, -0.5, 0.5)
            nn.init.uniform_(layer.bias, -0.5, 0.5)
    
    def _validate_architecture(self):
        """Validate that the layer architecture is mathematically possible."""
        errors = []
        
        # Check input layer
        if self.layers[0].in_features != self.input_size:
            errors.append(f"Input layer input size mismatch: expected {self.input_size}, got {self.layers[0].in_features}")
        
        # Check layer transitions
        for i in range(len(self.layers) - 1):
            current_output = self.layers[i].out_features
            next_input = self.layers[i + 1].in_features
            if current_output != next_input:
                errors.append(f"Layer {i} to {i+1} size mismatch: layer {i} output is {current_output}, but layer {i+1} input is {next_input}")
        
        # Check output layer
        if self.layers[-1].out_features != self.output_size:
            errors.append(f"Output layer output size mismatch: expected {self.output_size}, got {self.layers[-1].out_features}")
        
        # Check all sizes are positive
        for i, layer in enumerate(self.layers):
            if layer.in_features <= 0 or layer.out_features <= 0:
                errors.append(f"Layer {i} has invalid dimensions: ({layer.in_features}, {layer.out_features})")
        
        if errors:
            error_msg = "Architecture validation failed:\n" + "\n".join(f"  - {e}" for e in errors)
            raise ValueError(error_msg)
        
        print("Architecture validation passed")
        # Print architecture summary
        arch_str = f"Architecture: {self.input_size} -> "
        for i in range(len(self.layers) - 1):
            arch_str += f"{self.layers[i].out_features} -> "
        arch_str += f"{self.output_size}"
        print(arch_str)
    
    def forward(self, x):
        """Forward pass through the network."""
        # Hidden layers with ReLU activation
        for layer in self.layers[:-1]:
            x = F.relu(layer(x))
        
        # Output layer - return logits (CrossEntropyLoss expects logits, not softmax)
        # CrossEntropyLoss internally applies log_softmax + nll_loss
        # This is more numerically stable and gives better gradients than softmax + manual loss
        x = self.layers[-1](x)
        # Return logits - CrossEntropyLoss will handle softmax internally
        return x
    
    def get_predictions(self, outputs):
        """Get predictions from model outputs."""
        return torch.argmax(outputs, dim=1)
    
    def get_accuracy(self, predictions, Y):
        """Calculate accuracy."""
        correct = (predictions == Y).float()
        accuracy = correct.sum() / len(correct)
        return accuracy.item()
    
    def train_model(self, X_train, Y_train, alpha=0.1, iterations=1000, print_every=100):
        """Train the model."""
        import time
        self.train()  # Set to training mode
        criterion = nn.CrossEntropyLoss()
        optimizer = optim.SGD(self.parameters(), lr=alpha)
        
        print("Training model")
        iteration_times = []
        start_time = time.time()
        
        for i in tqdm(range(iterations)):
            iter_start = time.time()
            # Zero gradients
            optimizer.zero_grad()
            
            # Forward pass
            outputs = self.forward(X_train)
            
            # Compute loss
            loss = criterion(outputs, Y_train.long())
            
            # Backward pass
            loss.backward()
            
            # Update parameters
            optimizer.step()
            iter_end = time.time()
            
            # Record time from start
            elapsed_time = iter_end - start_time
            iteration_times.append(elapsed_time)
            
            if i % print_every == 0:
                print(f"Iteration: {i}")
                print("Getting predictions")
                preds = self.get_predictions(outputs)
                print("Predictions got")
                print("Getting accuracy")
                accuracy = self.get_accuracy(preds, Y_train)
                print(f"Accuracy: {accuracy}")
        
        # Save timing data
        import json
        with open('pytorch_timing.json', 'w') as f:
            json.dump({'iteration_times': iteration_times}, f)
        print(f"Timing data saved to pytorch_timing.json")
    
    def test(self, X_test, Y_test):
        """Test the model."""
        self.eval()  # Set to evaluation mode
        with torch.no_grad():
            outputs = self.forward(X_test)
            preds = self.get_predictions(outputs)
            print("Predictions got")
            accuracy = self.get_accuracy(preds, Y_test)
            print(f"Accuracy: {accuracy}")
    
    def save_params(self, filename):
        """Save model parameters."""
        print("Saving weights to file")
        torch.save(self.state_dict(), filename)
        print("Weights saved to file")


