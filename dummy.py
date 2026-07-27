import cupy as np
import numpy
import pickle


class Params:
    def __init__(self, num_layers, hidden_layer_sizes=None, weights_file=None, input_size=784, output_size=10):
        self.input_size = input_size
        self.output_size = output_size
        self.num_layers = num_layers
        
        if weights_file is None:
            # Initialize with default sizes (10x10 for hidden layers)
            self.input_layer = (np.random.rand(10, input_size) - 0.5, np.random.rand(10, 1) - 0.5)
            self.weights = [(np.random.rand(10, 10) - 0.5, np.random.rand(10, 1) - 0.5) for i in range(num_layers)]
            self.weights.insert(0, self.input_layer)
            
            # Modify layers based on hidden_layer_sizes dict if provided
            if hidden_layer_sizes is not None:
                self._modify_layers_from_dict(hidden_layer_sizes)
            
            # Validate the architecture
            self._validate_architecture()
            
            print("Weights initialized")
        else:
            with open(weights_file, 'rb') as f:
                loaded_weights = pickle.load(f)
            self.weights = []
            for weight, bias in loaded_weights:
                if isinstance(weight, numpy.ndarray):
                    weight = np.asarray(weight)
                if isinstance(bias, numpy.ndarray):
                    bias = np.asarray(bias)
                self.weights.append((weight, bias))
            print("Weights loaded from file")
    
    def _modify_layers_from_dict(self, hidden_layer_sizes):
        """
        Modify layers based on hidden_layer_sizes dict.
        Auto-adjusts adjacent layers to maintain connectivity.
        """
        # Get current layer sizes (output dimensions of each layer)
        current_sizes = []
        current_sizes.append(self.weights[0][0].shape[0])  # First layer output
        for i in range(1, len(self.weights) - 1):
            current_sizes.append(self.weights[i][0].shape[0])  # Hidden layer outputs
        # Last layer output is always output_size (10)
        
        # Apply modifications from dict
        modified_sizes = current_sizes.copy()
        for layer_idx, new_size in hidden_layer_sizes.items():
            if 0 <= layer_idx < len(modified_sizes):
                modified_sizes[layer_idx] = new_size
        
        # Auto-adjust adjacent layers
        # If layer i's output size changes, layer i+1's input size must change
        for layer_idx, new_size in hidden_layer_sizes.items():
            if 0 <= layer_idx < len(self.weights) - 1:
                # Modify the current layer's output size
                # This affects the next layer's input size
                next_layer_idx = layer_idx + 1
                if next_layer_idx < len(self.weights):
                    # Reinitialize next layer with new input size
                    old_weight, old_bias = self.weights[next_layer_idx]
                    new_input_size = new_size
                    new_output_size = old_weight.shape[0]  # Keep output size same
                    self.weights[next_layer_idx] = (
                        np.random.rand(new_output_size, new_input_size) - 0.5,
                        np.random.rand(new_output_size, 1) - 0.5
                    )
        
        # Reinitialize layers specified in dict
        for layer_idx, new_size in hidden_layer_sizes.items():
            if layer_idx == 0:
                # Input layer: (new_size, input_size)
                self.weights[0] = (
                    np.random.rand(new_size, self.input_size) - 0.5,
                    np.random.rand(new_size, 1) - 0.5
                )
            elif 0 < layer_idx < len(self.weights) - 1:
                # Hidden layer: (new_size, previous_layer_output)
                prev_layer_output = self.weights[layer_idx - 1][0].shape[0]
                self.weights[layer_idx] = (
                    np.random.rand(new_size, prev_layer_output) - 0.5,
                    np.random.rand(new_size, 1) - 0.5
                )
                # Also adjust next layer's input
                if layer_idx + 1 < len(self.weights):
                    next_weight, next_bias = self.weights[layer_idx + 1]
                    next_output = next_weight.shape[0]
                    self.weights[layer_idx + 1] = (
                        np.random.rand(next_output, new_size) - 0.5,
                        np.random.rand(next_output, 1) - 0.5
                    )
            # Note: We don't modify the last layer (output layer) from the dict
            # as it's fixed to output_size
    
    def _validate_architecture(self):
        """
        Validate that the layer architecture is mathematically possible.
        Checks that all layer transitions are valid.
        """
        errors = []
        
        # Check input layer
        if self.weights[0][0].shape[1] != self.input_size:
            errors.append(f"Input layer input size mismatch: expected {self.input_size}, got {self.weights[0][0].shape[1]}")
        
        # Check hidden layer transitions
        for i in range(len(self.weights) - 1):
            current_output = self.weights[i][0].shape[0]
            next_input = self.weights[i + 1][0].shape[1]
            if current_output != next_input:
                errors.append(f"Layer {i} to {i+1} size mismatch: layer {i} output is {current_output}, but layer {i+1} input is {next_input}")
        
        # Check output layer
        last_layer_input = self.weights[-1][0].shape[1]
        last_layer_output = self.weights[-1][0].shape[0]
        if last_layer_output != self.output_size:
            errors.append(f"Output layer output size mismatch: expected {self.output_size}, got {last_layer_output}")
        
        # Check all sizes are positive
        for i, (weight, bias) in enumerate(self.weights):
            if weight.shape[0] <= 0 or weight.shape[1] <= 0:
                errors.append(f"Layer {i} has invalid dimensions: {weight.shape}")
            if bias.shape[0] != weight.shape[0]:
                errors.append(f"Layer {i} bias size mismatch: weight output is {weight.shape[0]}, bias size is {bias.shape[0]}")
        
        if errors:
            error_msg = "Architecture validation failed:\n" + "\n".join(f"  - {e}" for e in errors)
            raise ValueError(error_msg)
        
        print("Architecture validation passed")
        # Print architecture summary
        arch_str = f"Architecture: {self.input_size} -> "
        for i in range(len(self.weights) - 1):
            arch_str += f"{self.weights[i][0].shape[0]} -> "
        arch_str += f"{self.output_size}"
        print(arch_str)
    
    def update_params(self, deltas, alpha):
        self.weights = [tuple(a - b * alpha for a, b in zip(t1, t2))
                        for t1, t2 in zip(self.weights, deltas)]


