"""
Direct test of cuDNN to diagnose the issue
"""
import cupy as cp
import ctypes
from ctypes import c_void_p, c_int, c_float, POINTER, byref
import platform

# Load cuDNN
if platform.system() == 'Windows':
    try:
        cudnn = ctypes.CDLL('cudnn64_8.dll')
        print("Loaded cudnn64_8.dll")
    except:
        try:
            cudnn = ctypes.CDLL('cudnn64_9.dll')
            print("Loaded cudnn64_9.dll")
        except:
            print("Could not load cuDNN")
            exit(1)
else:
    try:
        cudnn = ctypes.CDLL('libcudnn.so.8')
    except:
        try:
            cudnn = ctypes.CDLL('libcudnn.so.9')
        except:
            print("Could not load cuDNN")
            exit(1)

# Define function signatures
cudnn.cudnnCreate.argtypes = [POINTER(c_void_p)]
cudnn.cudnnCreate.restype = c_int

cudnn.cudnnCreateTensorDescriptor.argtypes = [POINTER(c_void_p)]
cudnn.cudnnCreateTensorDescriptor.restype = c_int

cudnn.cudnnDestroyTensorDescriptor.argtypes = [c_void_p]
cudnn.cudnnDestroyTensorDescriptor.restype = c_int

# Test which signature works for SetTensor4dDescriptor
handle = c_void_p()
result = cudnn.cudnnCreate(byref(handle))
print(f"cudnnCreate result: {result}")

if result == 0:
    desc = c_void_p()
    result = cudnn.cudnnCreateTensorDescriptor(byref(desc))
    print(f"cudnnCreateTensorDescriptor result: {result}")
    
    if result == 0:
        # Try 7 params: (desc, format, dataType, n, c, h, w)
        cudnn.cudnnSetTensor4dDescriptor.argtypes = [
            c_void_p, c_int, c_int, c_int, c_int, c_int, c_int
        ]
        cudnn.cudnnSetTensor4dDescriptor.restype = c_int
        
        result = cudnn.cudnnSetTensor4dDescriptor(
            desc, 0, 0,  # format=0 (NCHW), dataType=0 (FLOAT)
            1, 10, 1, 1  # n=1, c=10, h=1, w=1
        )
        print(f"SetTensor4dDescriptor (7 params: desc, format, dataType, n, c, h, w) result: {result}")
        
        if result != 0:
            # Try 6 params: (desc, dataType, n, c, h, w) - no format
            cudnn.cudnnSetTensor4dDescriptor.argtypes = [
                c_void_p, c_int, c_int, c_int, c_int, c_int
            ]
            result = cudnn.cudnnSetTensor4dDescriptor(
                desc, 0,  # dataType=0 (FLOAT)
                1, 10, 1, 1  # n=1, c=10, h=1, w=1
            )
            print(f"SetTensor4dDescriptor (6 params: desc, dataType, n, c, h, w) result: {result}")
        
        # Cleanup
        cudnn.cudnnDestroyTensorDescriptor(desc)
    cudnn.cudnnDestroy(handle)
