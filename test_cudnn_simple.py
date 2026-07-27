"""
Minimal cuDNN test - try the simplest possible case
"""
import cupy as cp
import ctypes
from ctypes import c_void_p, c_int, c_float, POINTER, byref
from cudnn_wrapper import (
    _cudnn_lib, _cudnn_handle, 
    CUDNN_DATA_FLOAT, CUDNN_TENSOR_NCHW, CUDNN_ACTIVATION_RELU
)

print("=" * 70)
print("Minimal cuDNN Test - Simplest Possible Case")
print("=" * 70)

# Create the simplest possible data: single element
# Actually, let's use a small 2D case that matches our use case exactly
n, c = 1, 10  # 1 batch, 10 channels
x = cp.array([[1.0, -1.0, 2.0, -2.0, 3.0, -3.0, 4.0, -4.0, 5.0, -5.0]], dtype=cp.float32)
y = cp.empty_like(x)

print(f"\nInput shape: {x.shape}")
print(f"Input data: {x}")

# Create descriptors
x_desc = c_void_p()
y_desc = c_void_p()
act_desc = c_void_p()

_cudnn_lib.cudnnCreateTensorDescriptor(byref(x_desc))
_cudnn_lib.cudnnCreateTensorDescriptor(byref(y_desc))
_cudnn_lib.cudnnCreateActivationDescriptor(byref(act_desc))

# Set descriptors - simplest case: [1, 10, 1, 1] for NCHW
result = _cudnn_lib.cudnnSetTensor4dDescriptor(
    x_desc, CUDNN_TENSOR_NCHW, CUDNN_DATA_FLOAT, n, c, 1, 1
)
print(f"\nSet x_desc: {result}")

result = _cudnn_lib.cudnnSetTensor4dDescriptor(
    y_desc, CUDNN_TENSOR_NCHW, CUDNN_DATA_FLOAT, n, c, 1, 1
)
print(f"Set y_desc: {result}")

result = _cudnn_lib.cudnnSetActivationDescriptor(act_desc, CUDNN_ACTIVATION_RELU, 0, 0.0)
print(f"Set act_desc: {result}")

# Set stream
try:
    _cudnn_lib.cudnnSetStream(_cudnn_handle, None)
except:
    pass

# Ensure CUDA context is current
import cupy.cuda.runtime as cuda_runtime
cuda_runtime.deviceSynchronize()

# Try activation forward
alpha = c_float(1.0)
beta = c_float(0.0)

print(f"\nCalling cudnnActivationForward...")
print(f"  Handle: {_cudnn_handle.value}")
print(f"  x_desc: {x_desc.value}")
print(f"  y_desc: {y_desc.value}")
print(f"  act_desc: {act_desc.value}")
print(f"  x ptr: {x.data.ptr}")
print(f"  y ptr: {y.data.ptr}")
print(f"  x is contiguous: {x.flags.c_contiguous}")
print(f"  x dtype: {x.dtype}")

# Verify data is actually on GPU
print(f"  x device: {x.device}")

result = _cudnn_lib.cudnnActivationForward(
    _cudnn_handle, act_desc,
    byref(alpha), x_desc, x.data.ptr,
    byref(beta), y_desc, y.data.ptr
)

print(f"\nResult: {result}")

if result == 0:
    print("[OK] Success!")
    print(f"Output: {y}")
    expected = cp.maximum(x, 0)
    print(f"Expected: {expected}")
    if cp.allclose(y, expected):
        print("[OK] Result matches!")
    else:
        print("[WARN] Result doesn't match")
elif result == 5000:
    print("[ERROR] Still getting CUDNN_STATUS_BAD_PARAM")
    print("\nThis suggests:")
    print("  1. cuDNN 9.x might have API changes")
    print("  2. The function signature might be wrong")
    print("  3. There might be a compatibility issue")
    
    # Try to get error string if available
    try:
        _cudnn_lib.cudnnGetErrorString.argtypes = [c_int]
        _cudnn_lib.cudnnGetErrorString.restype = ctypes.c_char_p
        error_str = _cudnn_lib.cudnnGetErrorString(result)
        print(f"  Error string: {error_str}")
    except:
        pass

# Cleanup
_cudnn_lib.cudnnDestroyTensorDescriptor(x_desc)
_cudnn_lib.cudnnDestroyTensorDescriptor(y_desc)
_cudnn_lib.cudnnDestroyActivationDescriptor(act_desc)
