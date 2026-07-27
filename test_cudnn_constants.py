"""
Test different cuDNN constants to find the correct values
"""
import cupy as cp
import ctypes
from ctypes import c_void_p, c_int, c_float, POINTER, byref, c_double
import platform

# Load cuDNN
if platform.system() == 'Windows':
    try:
        cudnn = ctypes.CDLL('cudnn64_9.dll')
        print("Loaded cudnn64_9.dll")
    except:
        cudnn = ctypes.CDLL('cudnn64_8.dll')
        print("Loaded cudnn64_8.dll")
else:
    try:
        cudnn = ctypes.CDLL('libcudnn.so.9')
    except:
        cudnn = ctypes.CDLL('libcudnn.so.8')

# Setup
cudnn.cudnnCreate.argtypes = [POINTER(c_void_p)]
cudnn.cudnnCreate.restype = c_int

cudnn.cudnnCreateActivationDescriptor.argtypes = [POINTER(c_void_p)]
cudnn.cudnnCreateActivationDescriptor.restype = c_int

cudnn.cudnnSetActivationDescriptor.argtypes = [
    c_void_p, c_int, c_int, c_double
]
cudnn.cudnnSetActivationDescriptor.restype = c_int

cudnn.cudnnCreateTensorDescriptor.argtypes = [POINTER(c_void_p)]
cudnn.cudnnCreateTensorDescriptor.restype = c_int

cudnn.cudnnSetTensor4dDescriptor.argtypes = [
    c_void_p, c_int, c_int, c_int, c_int, c_int, c_int
]
cudnn.cudnnSetTensor4dDescriptor.restype = c_int

cudnn.cudnnActivationForward.argtypes = [
    c_void_p, c_void_p, POINTER(c_float), c_void_p, c_void_p,
    POINTER(c_float), c_void_p, c_void_p
]
cudnn.cudnnActivationForward.restype = c_int

# Constants to try
# Common values across cuDNN versions:
CUDNN_DATA_FLOAT = 0
CUDNN_TENSOR_NCHW = 0

# Activation modes - these vary by version
# cuDNN 7.x: CUDNN_ACTIVATION_RELU = 1
# cuDNN 8.x/9.x: CUDNN_ACTIVATION_RELU = 0 or 1
# Let's try both
ACTIVATION_MODES = [0, 1, 2]

# reluNanOpt values
# CUDNN_NOT_PROPAGATE_NAN = 0
# CUDNN_PROPAGATE_NAN = 1
RELU_NAN_OPTS = [0, 1]

handle = c_void_p()
cudnn.cudnnCreate(byref(handle))

# Create test data
x_data = cp.random.randn(100, 10).astype(cp.float32)
y_data = cp.empty_like(x_data)

# Create tensor descriptors
x_desc = c_void_p()
y_desc = c_void_p()
cudnn.cudnnCreateTensorDescriptor(byref(x_desc))
cudnn.cudnnCreateTensorDescriptor(byref(y_desc))

cudnn.cudnnSetTensor4dDescriptor(
    x_desc, CUDNN_TENSOR_NCHW, CUDNN_DATA_FLOAT,
    100, 10, 1, 1
)
cudnn.cudnnSetTensor4dDescriptor(
    y_desc, CUDNN_TENSOR_NCHW, CUDNN_DATA_FLOAT,
    100, 10, 1, 1
)

# Try different activation descriptor configurations
print("Testing different activation descriptor configurations...")
for act_mode in ACTIVATION_MODES:
    for nan_opt in RELU_NAN_OPTS:
        act_desc = c_void_p()
        result = cudnn.cudnnCreateActivationDescriptor(byref(act_desc))
        if result == 0:
            result = cudnn.cudnnSetActivationDescriptor(
                act_desc, act_mode, nan_opt, 0.0
            )
            if result == 0:
                alpha = c_float(1.0)
                beta = c_float(0.0)
                result = cudnn.cudnnActivationForward(
                    handle, act_desc,
                    byref(alpha), x_desc, x_data.data.ptr,
                    byref(beta), y_desc, y_data.data.ptr
                )
                if result == 0:
                    print(f"SUCCESS! act_mode={act_mode}, nan_opt={nan_opt}")
                    # Verify
                    expected = cp.maximum(x_data, 0)
                    if cp.allclose(y_data, expected, rtol=1e-5):
                        print(f"  Result is correct!")
                        print(f"  CORRECT VALUES: CUDNN_ACTIVATION_RELU={act_mode}, reluNanOpt={nan_opt}")
                        break
                else:
                    print(f"  act_mode={act_mode}, nan_opt={nan_opt}: error {result}")
            else:
                print(f"  SetActivationDescriptor failed: act_mode={act_mode}, nan_opt={nan_opt}, error {result}")
