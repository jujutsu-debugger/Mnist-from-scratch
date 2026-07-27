"""
Custom CUDA Kernels for Neural Network Operations
This module contains hand-written CUDA kernels for maximum performance.
"""

import cupy as cp
import cupy as np

# Export flags for availability checking
__all__ = [
    'fused_bias_relu', 'fused_linear_relu', 'fused_softmax',
    '_fused_bias_relu_available', '_fused_full_kernel_available', '_softmax_kernel_available'
]

# ============================================================================
# Fused Linear + Bias + ReLU Kernel
# This is the BIGGEST performance win - fuses 3 operations into 1 kernel
# ============================================================================

# Fused Bias + ReLU Kernel (after matmul)
# This is more practical - we use CuPy's optimized matmul, then fuse bias+ReLU
# This avoids rewriting matmul (which CuPy already optimizes with cuBLAS)
_fused_bias_relu_kernel_code = r'''
extern "C" __global__
void fused_bias_relu(
    const float* Z,         // [out_size, batch_size] - pre-activation (after matmul)
    const float* bias,       // [out_size] - broadcasted
    float* Z_out,           // [out_size, batch_size] - Z with bias added
    float* A_out,           // [out_size, batch_size] - A = ReLU(Z + bias)
    int out_size,
    int batch_size
) {
    // Each thread processes one element
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_elements = out_size * batch_size;
    
    if (idx < total_elements) {
        int row = idx / batch_size;
        int col = idx % batch_size;
        
        // Add bias and apply ReLU
        float z = Z[idx] + bias[row];
        Z_out[idx] = z;
        A_out[idx] = z > 0.0f ? z : 0.0f;
    }
}
'''

try:
    _fused_bias_relu_kernel = cp.RawKernel(_fused_bias_relu_kernel_code, 'fused_bias_relu')
    _fused_bias_relu_available = True
    print("Custom fused bias+ReLU kernel compiled successfully")
except Exception as e:
    print(f"Warning: Could not compile fused bias+ReLU kernel: {e}")
    _fused_bias_relu_kernel = None
    _fused_bias_relu_available = False


# Full fused kernel (matmul + bias + ReLU) - may be slower than CuPy's matmul
# but included for completeness
_fused_linear_relu_kernel_code = r'''
extern "C" __global__
void fused_linear_relu_full(
    const float* weight,    // [out_size, in_size] - row-major
    const float* input,      // [in_size, batch_size] - row-major  
    const float* bias,       // [out_size] - broadcasted
    float* Z_output,        // [out_size, batch_size] - pre-activation (Z)
    float* A_output,        // [out_size, batch_size] - post-activation (A = ReLU(Z))
    int out_size,
    int in_size,
    int batch_size
) {
    // Each thread computes one output element: output[row][col]
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (row < out_size && col < batch_size) {
        // Compute dot product: weight[row] · input[:, col]
        // NOTE: Naive implementation - CuPy's matmul uses optimized cuBLAS
        // This kernel is mainly for demonstration
        float sum = 0.0f;
        for (int k = 0; k < in_size; ++k) {
            sum += weight[row * in_size + k] * input[k * batch_size + col];
        }
        
        // Add bias
        float z = sum + bias[row];
        
        // Store Z (pre-activation) for backward pass
        Z_output[row * batch_size + col] = z;
        
        // Apply ReLU and store A (post-activation)
        A_output[row * batch_size + col] = z > 0.0f ? z : 0.0f;
    }
}
'''

try:
    _fused_linear_relu_kernel = cp.RawKernel(_fused_linear_relu_kernel_code, 'fused_linear_relu_full')
    _fused_full_kernel_available = True
    print("Custom full fused linear+ReLU kernel compiled successfully")
except Exception as e:
    print(f"Warning: Could not compile full fused linear+ReLU kernel: {e}")
    _fused_linear_relu_kernel = None
    _fused_full_kernel_available = False


def fused_bias_relu(Z, bias, Z_output, A_output):
    """
    Fused operation: Z_output = Z + bias, A_output = ReLU(Z_output)
    Use this AFTER CuPy's optimized matmul.
    
    Args:
        Z: [out_size, batch_size] CuPy array (result of matmul)
        bias: [out_size, 1] or [out_size] CuPy array
        Z_output: [out_size, batch_size] CuPy array (pre-allocated)
        A_output: [out_size, batch_size] CuPy array (pre-allocated)
    """
    if not _fused_bias_relu_available:
        raise RuntimeError("Fused bias+ReLU kernel not available")
    
    out_size, batch_size = Z.shape
    
    # Ensure bias is the right shape
    if bias.ndim == 2:
        bias = bias.squeeze(1)  # [out_size, 1] -> [out_size]
    
    # Launch kernel
    threads_per_block = 256
    total_elements = out_size * batch_size
    blocks_per_grid = (total_elements + threads_per_block - 1) // threads_per_block
    
    _fused_bias_relu_kernel(
        (blocks_per_grid,),
        (threads_per_block,),
        (Z, bias, Z_output, A_output, out_size, batch_size)
    )
    
    return Z_output, A_output


def fused_linear_relu(weight, input, bias, Z_output, A_output):
    """
    Fused operation: Computes both Z = weight @ input + bias and A = ReLU(Z)
    
    Args:
        weight: [out_size, in_size] CuPy array
        input: [in_size, batch_size] CuPy array
        bias: [out_size, 1] or [out_size] CuPy array
        Z_output: [out_size, batch_size] CuPy array (pre-allocated) - pre-activation
        A_output: [out_size, batch_size] CuPy array (pre-allocated) - post-activation
    
    This fuses matrix multiplication, bias addition, and ReLU into a single kernel.
    NOTE: This naive matmul may be SLOWER than CuPy's optimized matmul.
    Prefer using CuPy's matmul + fused_bias_relu() instead.
    Returns both Z and A for backward pass.
    """
    if not _fused_full_kernel_available:
        raise RuntimeError("Full fused kernel not available")
    
    out_size, in_size = weight.shape
    _, batch_size = input.shape
    
    # Ensure bias is the right shape
    if bias.ndim == 2:
        bias = bias.squeeze(1)  # [out_size, 1] -> [out_size]
    
    # Configure kernel launch parameters
    # Use 16x16 thread blocks (optimal for most GPUs)
    threads_per_block = (16, 16)
    blocks_per_grid = (
        (batch_size + threads_per_block[0] - 1) // threads_per_block[0],
        (out_size + threads_per_block[1] - 1) // threads_per_block[1]
    )
    
    # Launch kernel
    _fused_linear_relu_kernel(
        blocks_per_grid,
        threads_per_block,
        (weight, input, bias, Z_output, A_output, out_size, in_size, batch_size)
    )
    
    return Z_output, A_output


# ============================================================================
# Optimized Softmax Kernel
# ============================================================================

_softmax_kernel_code = r'''
extern "C" __global__
void softmax_kernel(
    const float* input,     // [num_classes, batch_size] - row-major
    float* output,          // [num_classes, batch_size] - row-major
    int num_classes,
    int batch_size
) {
    int col = blockIdx.x * blockDim.x + threadIdx.x;  // batch index
    
    if (col < batch_size) {
        // Find max for this sample (column)
        float max_val = input[col];
        for (int i = 1; i < num_classes; ++i) {
            float val = input[i * batch_size + col];
            if (val > max_val) max_val = val;
        }
        
        // Compute exp(x - max) and sum
        float sum_exp = 0.0f;
        for (int i = 0; i < num_classes; ++i) {
            float val = input[i * batch_size + col] - max_val;
            output[i * batch_size + col] = expf(val);
            sum_exp += output[i * batch_size + col];
        }
        
        // Normalize
        for (int i = 0; i < num_classes; ++i) {
            output[i * batch_size + col] /= sum_exp;
        }
    }
}
'''

try:
    _softmax_kernel = cp.RawKernel(_softmax_kernel_code, 'softmax_kernel')
    _softmax_kernel_available = True
    print("Custom softmax kernel compiled successfully")
except Exception as e:
    print(f"Warning: Could not compile softmax kernel: {e}")
    _softmax_kernel = None
    _softmax_kernel_available = False


def fused_softmax(input, output):
    """
    Optimized softmax kernel.
    
    Args:
        input: [num_classes, batch_size] CuPy array
        output: [num_classes, batch_size] CuPy array (pre-allocated)
    """
    if not _softmax_kernel_available:
        raise RuntimeError("Softmax kernel not available")
    
    num_classes, batch_size = input.shape
    
    # Launch one thread block per batch sample
    threads_per_block = 256
    blocks_per_grid = (batch_size + threads_per_block - 1) // threads_per_block
    
    _softmax_kernel(
        (blocks_per_grid,),
        (threads_per_block,),
        (input, output, num_classes, batch_size)
    )
    
    return output
