import cupy as np
import cupy as cp
import numpy
import pickle
from tqdm import tqdm

# Try to import cuDNN wrapper for optimized activations
try:
    from cudnn_wrapper import get_cudnn_wrapper, is_cudnn_available
    _cudnn_available = is_cudnn_available()
    if _cudnn_available:
        print("[OK] cuDNN integration available - will use optimized activations")
    else:
        print("[INFO] cuDNN library not found - using CuPy operations (fallback)")
except ImportError:
    _cudnn_available = False
    get_cudnn_wrapper = None
    print("[INFO] cuDNN wrapper not available - using CuPy operations (fallback)")

# Custom kernels disabled by default - they add overhead for simple elementwise operations
# CuPy's built-in operations are already highly optimized
# Can be enabled for benchmarking via enable_custom_kernels()
_use_fused_kernel = False
_fused_bias_relu_available = False
_softmax_kernel_available = False

def enable_custom_kernels():
    """Enable custom kernels for benchmarking purposes."""
    global _use_fused_kernel, _fused_bias_relu_available, _softmax_kernel_available
    try:
        from custom_kernels import (
            fused_bias_relu, fused_softmax,
            _fused_bias_relu_available as kernel_avail, 
            _softmax_kernel_available as softmax_avail
        )
        _fused_bias_relu_available = kernel_avail
        _softmax_kernel_available = softmax_avail
        _use_fused_kernel = _fused_bias_relu_available
        return True
    except ImportError:
        return False

def disable_custom_kernels():
    """Disable custom kernels (default - uses CuPy's optimized operations)."""
    global _use_fused_kernel, _fused_bias_relu_available, _softmax_kernel_available
    _use_fused_kernel = False
    _fused_bias_relu_available = False
    _softmax_kernel_available = False

# ============================================================================
# Custom CUDA Kernels for Performance Optimization
# ============================================================================

# Fused Bias + ReLU kernel (elementwise operation)
# This fuses: output = max(input + bias, 0) in a single kernel launch
_fused_bias_relu_kernel = cp.ElementwiseKernel(
    'float32 x, float32 bias',
    'float32 y',
    'y = max(x + bias, 0.0f)',
    'fused_bias_relu',
    reduce_dims=False
)

# Fused ReLU derivative kernel (for backward pass)
# Computes: output = input * (x > 0 ? 1 : 0)
_relu_deriv_kernel = cp.ElementwiseKernel(
    'float32 dA, float32 Z',
    'float32 dZ',
    'dZ = dA * (Z > 0.0f ? 1.0f : 0.0f)',
    'relu_deriv',
    reduce_dims=False
)

# Optimized scatter subtract kernel for one-hot elimination
# Subtracts 1.0 at specific (row, col) positions
_scatter_subtract_kernel_code = r'''
extern "C" __global__
void scatter_subtract(float* dZ, const int* labels, const int* indices, int batch_size) {
    int idx = blockDim.x * blockIdx.x + threadIdx.x;
    if (idx < batch_size) {
        int row = labels[idx];
        int col = indices[idx];
        // Assuming dZ is (num_classes, batch_size) - row-major
        // dZ[row * batch_size + col] -= 1.0f;
        atomicAdd(&dZ[row * batch_size + col], -1.0f);
    }
}
'''

try:
    _scatter_subtract_kernel = cp.RawKernel(_scatter_subtract_kernel_code, 'scatter_subtract')
except Exception as e:
    print(f"Warning: Could not compile scatter_subtract kernel: {e}")
    _scatter_subtract_kernel = None


class Utils:
    def softmax(self, Z):
        # Optimized softmax with numerical stability - use float32 for speed
        # Manual implementation optimized for CuPy
        Z = Z.astype(np.float32)  # Ensure float32 upfront
        Z_max = np.max(Z, axis=0, keepdims=True)
        Z_shifted = Z - Z_max  # Broadcasting subtraction
        exp_Z = np.exp(Z_shifted)
        sum_exp = np.sum(exp_Z, axis=0, keepdims=True)
        return exp_Z / sum_exp
    
    def ReLU(self,Z):
        return np.maximum(Z, 0)
    
    def ReLU_deriv(self,Z):
        return Z > 0
    
    def one_hot(self, Y):
        # Optimized one-hot encoding - avoid transpose
        # Note: This is now only used as fallback, backward_pass uses direct indexing
        # These operations cause GPU sync, but one_hot is only used as fallback
        size = int(Y.size)
        max_val = int(Y.max())
        one_hot_Y = np.zeros((max_val + 1, size), dtype=np.float32)
        one_hot_Y[Y, np.arange(size)] = 1.0
        return one_hot_Y
    

class MLops:
    def __init__(self, num_layers, hidden_layer_sizes=None, weights_file=None):
        self.Utils = Utils()
        self.Params = Params(num_layers, hidden_layer_sizes, weights_file)
        self.layer_outs = []
        # Pre-allocate memory buffers for better performance
        self._init_memory_buffers()
        # Create CUDA stream for async operations (if supported)
        try:
            self.stream = cp.cuda.Stream(non_blocking=True)
        except:
            self.stream = None
        # Initialize cuDNN wrapper if available
        self.cudnn_wrapper = None
        if _cudnn_available and get_cudnn_wrapper is not None:
            try:
                self.cudnn_wrapper = get_cudnn_wrapper()
                if self.cudnn_wrapper is not None:
                    print("[OK] cuDNN wrapper initialized successfully")
                else:
                    print("[WARN] cuDNN wrapper returned None - will use CuPy fallback")
            except Exception as e:
                print(f"[WARN] Could not initialize cuDNN wrapper: {e} - using CuPy fallback")
                self.cudnn_wrapper = None
        else:
            if _cudnn_available:
                print("[WARN] cuDNN available but get_cudnn_wrapper is None - using CuPy fallback")
    
    def _init_memory_buffers(self):
        """Pre-allocate memory buffers to avoid repeated allocations."""
        num_layers = len(self.Params.weights)
        # We'll allocate buffers on first forward pass when we know the batch size
        self.buffers_initialized = False
        self.layer_Z_buffers = [None] * num_layers
        self.layer_A_buffers = [None] * num_layers
        # Pre-allocate gradient buffers for backward pass
        self.grad_buffers_initialized = False
        self.dW_buffers = [None] * num_layers
        self.dB_buffers = [None] * num_layers
        # Pre-allocate dZ buffer and batch indices (will be resized on first use)
        self.dZ_buffer = None
        self.batch_indices = None
        self.last_batch_size = None
        # Buffers for hidden layer dZ in backward pass (will be allocated when needed)
        self.dZ_hidden_buffers = []

    def forward_pass(self, input):
        # Pre-allocate layer_outs list
        num_layers = len(self.Params.weights)
        batch_size = input.shape[1]
        
        # Initialize buffers on first call or if batch size changed
        if not self.buffers_initialized or (self.layer_Z_buffers[0] is not None and self.layer_Z_buffers[0].shape[1] != batch_size):
            for i, (weight, bias) in enumerate(self.Params.weights):
                out_size = weight.shape[0]
                self.layer_Z_buffers[i] = np.empty((out_size, batch_size), dtype=np.float32)
                self.layer_A_buffers[i] = np.empty((out_size, batch_size), dtype=np.float32)
            self.buffers_initialized = True
        
        # Pre-allocate layer_outs list
        if len(self.layer_outs) != num_layers:
            self.layer_outs = [None] * num_layers
        
        # Hidden layers with ReLU - optimized in-place operations
        for i, (weight, bias) in enumerate(self.Params.weights[:-1]):
            # Use CuPy's optimized matmul (uses cuBLAS internally)
            np.matmul(weight, input, out=self.layer_Z_buffers[i])
            
            # Use custom fused bias+ReLU kernel if enabled (for benchmarking)
            if _use_fused_kernel and _fused_bias_relu_available:
                try:
                    from custom_kernels import fused_bias_relu
                    fused_bias_relu(self.layer_Z_buffers[i], bias, 
                                   self.layer_Z_buffers[i], self.layer_A_buffers[i])
                    self.layer_outs[i] = (self.layer_Z_buffers[i], self.layer_A_buffers[i])
                    input = self.layer_A_buffers[i]
                except Exception:
                    # Fallback to standard operations if kernel fails
                    self.layer_Z_buffers[i] += bias
                    np.maximum(self.layer_Z_buffers[i], 0, out=self.layer_A_buffers[i])
                    self.layer_outs[i] = (self.layer_Z_buffers[i], self.layer_A_buffers[i])
                    input = self.layer_A_buffers[i]
            else:
                # Standard operations (bias, ReLU separately) - default optimized path
                self.layer_Z_buffers[i] += bias
                # Use cuDNN ReLU if available, otherwise use CuPy's maximum
                if self.cudnn_wrapper is not None:
                    try:
                        self.cudnn_wrapper.relu_forward(
                            self.layer_Z_buffers[i], 
                            self.layer_A_buffers[i]
                        )
                    except Exception:
                        # Fallback to CuPy if cuDNN fails
                        np.maximum(self.layer_Z_buffers[i], 0, out=self.layer_A_buffers[i])
                else:
                    np.maximum(self.layer_Z_buffers[i], 0, out=self.layer_A_buffers[i])
                self.layer_outs[i] = (self.layer_Z_buffers[i], self.layer_A_buffers[i])
                input = self.layer_A_buffers[i]
                    
        # Output layer with softmax
        final_weight, final_bias = self.Params.weights[-1]
        np.matmul(final_weight, input, out=self.layer_Z_buffers[-1])
        self.layer_Z_buffers[-1] += final_bias
        
        # Use custom softmax kernel if enabled (for benchmarking)
        if _softmax_kernel_available:
            try:
                from custom_kernels import fused_softmax
                if not hasattr(self, '_softmax_output_buffer') or self._softmax_output_buffer.shape != self.layer_Z_buffers[-1].shape:
                    self._softmax_output_buffer = np.empty_like(self.layer_Z_buffers[-1])
                fused_softmax(self.layer_Z_buffers[-1], self._softmax_output_buffer)
                final_activated_out = self._softmax_output_buffer
            except Exception:
                # Fallback to standard softmax
                final_activated_out = self.Utils.softmax(self.layer_Z_buffers[-1])
        else:
            # Use cuDNN softmax if available, otherwise use CuPy's optimized softmax
            if self.cudnn_wrapper is not None:
                try:
                    # Pre-allocate softmax output buffer if needed
                    if not hasattr(self, '_softmax_output_buffer') or self._softmax_output_buffer.shape != self.layer_Z_buffers[-1].shape:
                        self._softmax_output_buffer = np.empty_like(self.layer_Z_buffers[-1])
                    self.cudnn_wrapper.softmax_forward(
                        self.layer_Z_buffers[-1],
                        self._softmax_output_buffer
                    )
                    final_activated_out = self._softmax_output_buffer
                except Exception:
                    # Fallback to CuPy softmax if cuDNN fails
                    final_activated_out = self.Utils.softmax(self.layer_Z_buffers[-1])
            else:
                # Use optimized softmax (CuPy's operations are already highly optimized) - default
                final_activated_out = self.Utils.softmax(self.layer_Z_buffers[-1])
        
        self.layer_outs[-1] = (self.layer_Z_buffers[-1], final_activated_out)
        

    def get_predictions(self, A2):
        return np.argmax(A2, 0)

    def get_accuracy(self, predictions, Y):
        # Removed print statement - it causes GPU synchronization!
        # Note: This function WILL cause GPU sync when called (needed for accuracy)
        # But we only call it every print_every iterations, so impact is minimal
        accuracy = np.sum(predictions == Y) / Y.size
        return float(accuracy)  # Convert to float (causes sync, but necessary)


    def backward_pass(self, Label, X, m):
        # Pre-allocate deltas list
        num_layers = len(self.layer_outs)
        deltas = [None] * num_layers
        
        # Initialize gradient buffers if needed
        if not self.grad_buffers_initialized:
            for i, (weight, bias) in enumerate(self.Params.weights):
                self.dW_buffers[i] = np.empty_like(weight)
                self.dB_buffers[i] = np.empty_like(bias)
            self.grad_buffers_initialized = True
        
        # Optimized: Eliminate one-hot matrix - use direct scatter operation
        Zl, AL = self.layer_outs[-1]
        batch_size = AL.shape[1]
        
        # Pre-allocate batch_indices if batch size changed
        if self.batch_indices is None or self.last_batch_size != batch_size:
            self.batch_indices = np.arange(batch_size, dtype=np.int32)
            self.dZ_buffer = np.empty_like(AL)
            self.last_batch_size = batch_size
        
        # Ensure Label is a CuPy array for proper indexing
        if not isinstance(Label, np.ndarray):
            Label = np.asarray(Label, dtype=np.int32)
        else:
            Label = Label.astype(np.int32)
        
        # Optimized: Compute dZ = AL - one_hot more efficiently
        # Use in-place operations on the buffer to avoid extra memory allocation
        np.copyto(self.dZ_buffer, AL)  # Copy AL to buffer
        # Scatter subtract 1 at label positions (only modifies where needed)
        # This is faster than creating a full one-hot matrix
        self.dZ_buffer[Label, self.batch_indices] -= 1.0
        dZ = self.dZ_buffer
        
        A_prev = self.layer_outs[-2][1]
        WL, BL = self.Params.weights[-1]
        # Pre-compute 1/m to avoid repeated division
        inv_m = 1.0 / m
        # Use matmul instead of dot, write directly to pre-allocated buffer
        np.matmul(dZ, A_prev.T, out=self.dW_buffers[-1])
        self.dW_buffers[-1] *= inv_m
        # Sum and scale in-place
        np.sum(dZ, axis=1, keepdims=True, out=self.dB_buffers[-1])
        self.dB_buffers[-1] *= inv_m
        deltas[-1] = (self.dW_buffers[-1], self.dB_buffers[-1])

        dA = np.matmul(WL.T, dZ)

        for i in range(len(self.layer_outs) - 2, -1, -1):
            Zi, Ai = self.layer_outs[i]
            Wi, Bi = self.Params.weights[i]

            # Pre-allocate dZ buffer if needed
            if i >= len(self.dZ_hidden_buffers) or self.dZ_hidden_buffers[i] is None or self.dZ_hidden_buffers[i].shape != dA.shape:
                # Extend list if needed
                while len(self.dZ_hidden_buffers) <= i:
                    self.dZ_hidden_buffers.append(None)
                self.dZ_hidden_buffers[i] = np.empty_like(dA)
            
            # Use in-place ReLU derivative (faster than custom kernel due to less overhead)
            # Custom kernels add overhead; CuPy's built-in operations are already optimized
            np.multiply(dA, (Zi > 0), out=self.dZ_hidden_buffers[i])
            dZ = self.dZ_hidden_buffers[i]

            if i == 0:
                A_prev = X
            else:
                A_prev = self.layer_outs[i-1][1]

            # Use matmul instead of dot, write directly to pre-allocated buffer
            np.matmul(dZ, A_prev.T, out=self.dW_buffers[i])
            self.dW_buffers[i] *= inv_m
            # Sum and scale in-place
            np.sum(dZ, axis=1, keepdims=True, out=self.dB_buffers[i])
            self.dB_buffers[i] *= inv_m
            deltas[i] = (self.dW_buffers[i], self.dB_buffers[i])

            dA = np.matmul(Wi.T, dZ)

        return deltas


class Params:
    def __init__(self, num_layers, hidden_layer_sizes, weights_file=None, input_size = 784):
        if weights_file is None:
            # Use float32 for better performance
            self.input_layer = (np.random.rand(10, input_size, dtype=np.float32)-0.5, np.random.rand(10,1, dtype=np.float32)-0.5)
            self.weights = [(np.random.rand(10,10, dtype=np.float32)-0.5, np.random.rand(10,1, dtype=np.float32)-0.5) for i in range(num_layers)]
            self.weights.insert(0, self.input_layer)
            if hidden_layer_sizes is not None:
                self._validate_layer_indices(hidden_layer_sizes, num_layers)
                self._modify_layers_from_dict(hidden_layer_sizes)
            
            # Validate the architecture
            self.input_size = input_size
            self.output_size = 10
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
    
    def _validate_layer_indices(self, hidden_layer_sizes, num_layers):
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
            # Valid indices are 1 to num_layers-1
        
        if errors:
            error_msg = "Invalid layer indices in hidden_layer_sizes:\n" + "\n".join(f"  - {e}" for e in errors)
            if valid_range:
                error_msg += f"\nValid layer indices for num_layers={num_layers} are: {valid_range}"
            else:
                error_msg += f"\nNo valid hidden layers for num_layers={num_layers} (must be > 1)"
            raise ValueError(error_msg)

    def _modify_layers_from_dict(self, hidden_layer_sizes):
        current_sizes = []
        current_sizes.append(self.weights[0][0].shape[0])

        [current_sizes.append(self.weights[i][0].shape[0]) for i in range(1, len(self.weights)-1)]

        modified_sizes = current_sizes.copy()
        for layer_ids, new_size in hidden_layer_sizes.items():
            if 0 <= layer_ids < len(modified_sizes):
                modified_sizes[layer_ids] = new_size

        for layer_idx, new_size in hidden_layer_sizes.items():
            if 0 <= layer_idx < len(self.weights) - 1:
                next_layer_idx = layer_idx + 1
                if next_layer_idx < len(self.weights):
                    old_weight, old_bias = self.weights[next_layer_idx]
                    new_input_size = new_size
                    new_output_size = old_weight.shape[0]
                    self.weights[next_layer_idx] = (
                        np.random.rand(new_output_size, new_input_size, dtype=np.float32) - 0.5,
                        np.random.rand(new_output_size, 1, dtype=np.float32) - 0.5
                    )

        for layer_idx, new_size in hidden_layer_sizes.items():
            if layer_idx == 0:
                self.weights[0] = (
                    np.random.rand(new_size, self.input_size, dtype=np.float32) - 0.5,
                    np.random.rand(new_size, 1, dtype=np.float32) - 0.5
                )
            elif 0 < layer_idx < len(self.weights) - 1:
                prev_layer_output = self.weights[layer_idx - 1][0].shape[0]
                self.weights[layer_idx] = (
                    np.random.rand(new_size, prev_layer_output, dtype=np.float32) - 0.5,
                    np.random.rand(new_size, 1, dtype=np.float32) - 0.5
                )
                if layer_idx + 1 < len(self.weights):
                    next_weight, next_bias = self.weights[layer_idx + 1]
                    next_output = next_weight.shape[0]
                    self.weights[layer_idx + 1] = (
                        np.random.rand(next_output, new_size, dtype=np.float32) - 0.5,
                        np.random.rand(next_output, 1, dtype=np.float32) - 0.5
                    )

    def _validate_architecture(self):
        errors = []

        if self.weights[0][0].shape[1] != self.input_size:
            errors.append(f"Input layer input size mismatch: expected {self.input_size}, got {self.weights[0][0].shape[1]}")

        for i in range(len(self.weights) - 1):
            current_output = self.weights[i][0].shape[0]
            next_input = self.weights[i+1][0].shape[1]
            if current_output != next_input:
                errors.append(f"Layer {i} to {i+1} size mismatch: layer {i} output is {current_output}, but layer {i+1} input is {next_input}")

        last_layer_input = self.weights[-1][0].shape[1]
        last_layer_output = self.weights[-1][0].shape[0]
        if last_layer_output != self.output_size:
            errors.append(f"Output layer output size mismatch: expected {self.output_size}, got {last_layer_output}")

        for i, (weight, bias) in enumerate(self.weights):
            if weight.shape[0] <= 0 or weight.shape[1] <= 0:
                errors.append(f"Layer {i} has invalid dimensions: {weight.shape}")
            if bias.shape[0] != weight.shape[0]:
                errors.append(f"Layer {i} bias size mismatch: weight output is {weight.shape[0]}, bias size is {bias.shape[0]}")

        if errors:
            error_msg = "Architecture validation failed:\n" + "\n".join(f"  - {e}" for e in errors)
            raise ValueError(error_msg)

        print("Architecture validation passed")
        arch_str = f"Architecture: {self.input_size} -> "
        for i in range(len(self.weights) - 1):
            arch_str += f"{self.weights[i][0].shape[0]} -> "
        arch_str += f"{self.output_size}"
        print(arch_str)

    def update_params(self, deltas, alpha):
        # In-place parameter updates for better performance
        for i, (weight, bias) in enumerate(self.weights):
            dW, dB = deltas[i]
            # In-place operations - no new arrays created
            # dW and dB are already scaled by 1/m in backward_pass
            weight -= dW * alpha
            bias -= dB * alpha

class Model:
    def __init__(self, num_layers, hidden_layer_sizes=None, weights_file=None, input_size = 784):
        self.MLops = MLops(num_layers, hidden_layer_sizes, weights_file)

        
    def save_params(self, filename):
        print("Saving weights to file")
        with open(filename, 'wb') as f:
            pickle.dump(self.MLops.Params.weights, f)
        print("Weights saved to file")

    def test(self, X, Y):
        self.MLops.forward_pass(X)
        preds = self.MLops.get_predictions(self.MLops.layer_outs[-1][1])
        print("Predictions got")
        print(f"Accuracy: {self.MLops.get_accuracy(preds, Y)}")

    def train(self, X, Y, m, alpha, iterations, print_every, benchmark_mode=False):
        import time
        if not benchmark_mode:
            print("Training model")
        iteration_times = []
        start_time = time.time()
        
        # Pre-sync to ensure clean start
        cp.cuda.Stream.null.synchronize()
        
        for i in tqdm(range(iterations), disable=benchmark_mode):
            self.MLops.forward_pass(X)
            deltas = self.MLops.backward_pass(Y, X, m)
            self.MLops.Params.update_params(deltas, alpha)
            
            # Record time from start
            # Note: We don't sync here to avoid blocking - operations are async
            iter_end = time.time()
            elapsed_time = iter_end - start_time
            iteration_times.append(elapsed_time)
            
            if i % print_every == 0 and not benchmark_mode:
                # Force sync only when printing (necessary for accuracy)
                cp.cuda.Stream.null.synchronize()
                preds = self.MLops.get_predictions(self.MLops.layer_outs[-1][1])
                accuracy = self.MLops.get_accuracy(preds, Y)
                print(f"Iteration: {i}, Accuracy: {accuracy}")
        
        # Final sync for accurate timing
        cp.cuda.Stream.null.synchronize()
        total_time = time.time() - start_time
        
        # Save timing data
        import json
        with open('cupy_timing.json', 'w') as f:
            json.dump({'iteration_times': iteration_times}, f)
        
        if not benchmark_mode:
            print(f"Timing data saved to cupy_timing.json")
        
        return {
            'total_time': total_time,
            'avg_time_per_iter': total_time / iterations,
            'iterations_per_sec': iterations / total_time,
            'iteration_times': iteration_times
        }

                
        
