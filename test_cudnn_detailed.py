"""
Detailed cuDNN test to diagnose error 5000
"""
import cupy as cp
import ctypes
from ctypes import c_void_p, c_int, c_float, POINTER, byref
from cudnn_wrapper import _cudnn_lib, _cudnn_handle, CUDNN_DATA_FLOAT, CUDNN_TENSOR_NCHW

print("=" * 70)
print("cuDNN Detailed Diagnostics")
print("=" * 70)

# Test tensor descriptor creation
print("\n1. Testing tensor descriptor creation...")
x_desc = c_void_p()
result = _cudnn_lib.cudnnCreateTensorDescriptor(byref(x_desc))
print(f"   cudnnCreateTensorDescriptor result: {result}")

if result == 0:
    print("   [OK] Tensor descriptor created")
    
    # Test setting descriptor with different values
    print("\n2. Testing cudnnSetTensor4dDescriptor...")
    
    # Try with standard values
    test_cases = [
        ("Standard", CUDNN_TENSOR_NCHW, CUDNN_DATA_FLOAT, 10, 100, 1, 1),
        ("Alternative format", 1, CUDNN_DATA_FLOAT, 10, 100, 1, 1),  # Try format=1
        ("Alternative data type", CUDNN_TENSOR_NCHW, 1, 10, 100, 1, 1),  # Try dataType=1
    ]
    
    for name, format_val, data_type, n, c, h, w in test_cases:
        result = _cudnn_lib.cudnnSetTensor4dDescriptor(
            x_desc, format_val, data_type, n, c, h, w
        )
        print(f"   {name}: format={format_val}, dataType={data_type}, n={n}, c={c}, h={h}, w={w}")
        print(f"      Result: {result}")
        if result == 0:
            print(f"      [OK] This combination works!")
            break
        elif result == 5000:
            print(f"      [ERROR] CUDNN_STATUS_BAD_PARAM - wrong parameter")
        else:
            print(f"      [ERROR] Unknown error: {result}")
    
    # Cleanup
    _cudnn_lib.cudnnDestroyTensorDescriptor(x_desc)
else:
    print(f"   [ERROR] Failed to create tensor descriptor: {result}")

# Test activation descriptor
print("\n3. Testing activation descriptor...")
act_desc = c_void_p()
result = _cudnn_lib.cudnnCreateActivationDescriptor(byref(act_desc))
print(f"   cudnnCreateActivationDescriptor result: {result}")

if result == 0:
    # Try setting activation descriptor with different values
    test_modes = [0, 1, 2, 3]  # Try different activation modes
    for mode in test_modes:
        result = _cudnn_lib.cudnnSetActivationDescriptor(act_desc, mode, 0, 0.0)
        print(f"   Mode {mode}: result={result}")
        if result == 0:
            print(f"      [OK] Mode {mode} works!")
            break
    
    _cudnn_lib.cudnnDestroyActivationDescriptor(act_desc)

print("\n" + "=" * 70)
print("If all tests fail, the issue is likely:")
print("  1. Wrong constant values for your cuDNN version")
print("  2. Function signature mismatch")
print("  3. Need to check cuDNN header files for correct values")
print("=" * 70)
