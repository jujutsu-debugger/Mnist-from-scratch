"""
Test cuDNN activation forward to find the real issue
"""
import cupy as cp
import ctypes
from ctypes import c_void_p, c_int, c_float, POINTER, byref
import platform

# Load cuDNN
if platform.system() == 'Windows':
    try:
        cudnn = ctypes.CDLL('cudnn64_9.dll')
    except:
        try:
            cudnn = ctypes.CDLL('cudnn64_8.dll')
        except:
            print("Could not load cuDNN")
            exit(1)
else:
    try:
        cudnn = ctypes.CDLL('libcudnn.so.9')
    except:
        try:
            cudnn = ctypes.CDLL('libcudnn.so.8')
        except:
            print("Could not load cuDNN")
            exit(1)

# Constants
CUDNN_DATA_FLOAT = 0
CUDNN_TENSOR_NCHW = 0
CUDNN_ACTIVATION_RELU = 0

# Setup functions
cudnn.cudnnCreate.argtypes = [POINTER(c_void_p)]
cudnn.cudnnCreate.restype = c_int

cudnn.cudnnCreateTensorDescriptor.argtypes = [POINTER(c_void_p)]
cudnn.cudnnCreateTensorDescriptor.restype = c_int

cudnn.cudnnDestroyTensorDescriptor.argtypes = [c_void_p]
cudnn.cudnnDestroyTensorDescriptor.restype = c_int

cudnn.cudnnSetTensor4dDescriptor.argtypes = [
    c_void_p, c_int, c_int, c_int, c_int, c_int, c_int
]
cudnn.cudnnSetTensor4dDescriptor.restype = c_int

# Try Ex version with explicit strides
try:
    cudnn.cudnnSetTensor4dDescriptorEx.argtypes = [
        c_void_p, c_int, c_int, c_int, c_int, c_int, c_int, c_int, c_int, c_int
    ]
    cudnn.cudnnSetTensor4dDescriptorEx.restype = c_int
    has_ex_version = True
except AttributeError:
    has_ex_version = False

cudnn.cudnnCreateActivationDescriptor.argtypes = [POINTER(c_void_p)]
cudnn.cudnnCreateActivationDescriptor.restype = c_int

cudnn.cudnnDestroyActivationDescriptor.argtypes = [c_void_p]
cudnn.cudnnDestroyActivationDescriptor.restype = c_int

cudnn.cudnnSetActivationDescriptor.argtypes = [
    c_void_p, c_int, c_int, ctypes.c_double
]
cudnn.cudnnSetActivationDescriptor.restype = c_int

cudnn.cudnnActivationForward.argtypes = [
    c_void_p, c_void_p, POINTER(c_float), c_void_p, c_void_p,
    POINTER(c_float), c_void_p, c_void_p
]
cudnn.cudnnActivationForward.restype = c_int

# Try to set stream
try:
    cudnn.cudnnSetStream.argtypes = [c_void_p, c_void_p]
    cudnn.cudnnSetStream.restype = c_int
    has_set_stream = True
except AttributeError:
    has_set_stream = False
    print("cudnnSetStream not available")

# Create handle
handle = c_void_p()
result = cudnn.cudnnCreate(byref(handle))
print(f"1. cudnnCreate: {result}")

if result == 0:
    # Create activation descriptor
    act_desc = c_void_p()
    result = cudnn.cudnnCreateActivationDescriptor(byref(act_desc))
    print(f"2. cudnnCreateActivationDescriptor: {result}")
    
    if result == 0:
        # Set activation descriptor
        # cudnnSetActivationDescriptor(actDesc, mode, reluNanOpt, coef)
        result = cudnn.cudnnSetActivationDescriptor(
            act_desc, CUDNN_ACTIVATION_RELU, 0, 0.0
        )
        print(f"3. cudnnSetActivationDescriptor: {result}")
        
        if result == 0:
            # Create tensor descriptors
            x_desc = c_void_p()
            y_desc = c_void_p()
            result = cudnn.cudnnCreateTensorDescriptor(byref(x_desc))
            print(f"4. cudnnCreateTensorDescriptor (x): {result}")
            result = cudnn.cudnnCreateTensorDescriptor(byref(y_desc))
            print(f"5. cudnnCreateTensorDescriptor (y): {result}")
            
            if result == 0:
                # Create test data: [batch_size=100, out_size=10] = [N, C]
                batch_size = 100
                out_size = 10
                x_data = cp.random.randn(batch_size, out_size).astype(cp.float32)
                y_data = cp.empty_like(x_data)
                
                # Set tensor descriptors: [N, C, H, W] = [100, 10, 1, 1]
                # For row-major [N, C] data, strides should be: [C, 1, C, C] = [out_size, 1, out_size, out_size]
                if has_ex_version:
                    # Use Ex version with explicit strides
                    result = cudnn.cudnnSetTensor4dDescriptorEx(
                        x_desc, CUDNN_DATA_FLOAT,
                        batch_size, out_size, 1, 1,  # n, c, h, w
                        out_size, 1, out_size, out_size  # nStride, cStride, hStride, wStride
                    )
                    print(f"6. cudnnSetTensor4dDescriptorEx (x): {result}")
                    
                    result = cudnn.cudnnSetTensor4dDescriptorEx(
                        y_desc, CUDNN_DATA_FLOAT,
                        batch_size, out_size, 1, 1,  # n, c, h, w
                        out_size, 1, out_size, out_size  # nStride, cStride, hStride, wStride
                    )
                    print(f"7. cudnnSetTensor4dDescriptorEx (y): {result}")
                else:
                    # Use standard version
                    result = cudnn.cudnnSetTensor4dDescriptor(
                        x_desc, CUDNN_TENSOR_NCHW, CUDNN_DATA_FLOAT,
                        batch_size, out_size, 1, 1
                    )
                    print(f"6. cudnnSetTensor4dDescriptor (x): {result}")
                    
                    result = cudnn.cudnnSetTensor4dDescriptor(
                        y_desc, CUDNN_TENSOR_NCHW, CUDNN_DATA_FLOAT,
                        batch_size, out_size, 1, 1
                    )
                    print(f"7. cudnnSetTensor4dDescriptor (y): {result}")
                
                if result == 0:
                    # Set stream to default (NULL)
                    if has_set_stream:
                        default_stream = c_void_p(None)
                        stream_result = cudnn.cudnnSetStream(handle, default_stream)
                        print(f"7.5. cudnnSetStream: {stream_result}")
                    
                    # Synchronize CUDA
                    cp.cuda.Stream.null.synchronize()
                    
                    # Call activation forward
                    alpha = c_float(1.0)
                    beta = c_float(0.0)
                    
                    print(f"8. Calling cudnnActivationForward...")
                    print(f"   handle.value: {handle.value}")
                    print(f"   act_desc.value: {act_desc.value}")
                    print(f"   x_desc.value: {x_desc.value}")
                    print(f"   y_desc.value: {y_desc.value}")
                    print(f"   x_data.ptr: {x_data.data.ptr}")
                    print(f"   y_data.ptr: {y_data.data.ptr}")
                    print(f"   x_data.shape: {x_data.shape}, contiguous: {x_data.flags.c_contiguous}")
                    
                    # Try the call
                    result = cudnn.cudnnActivationForward(
                        handle, act_desc,
                        byref(alpha), x_desc, x_data.data.ptr,
                        byref(beta), y_desc, y_data.data.ptr
                    )
                    print(f"9. cudnnActivationForward result: {result}")
                    
                    # If it fails, try checking if descriptors are valid
                    if result != 0:
                        print("\nTroubleshooting:")
                        print("  - All descriptors created successfully")
                        print("  - Data pointers are valid")
                        print("  - Shape matches descriptor")
                        print("  - Issue is likely in activation descriptor or function call")
                        print("\nTrying alternative: Check if activation mode constant is correct...")
                        # Try different activation modes or check if constants are wrong
                    
                    if result == 0:
                        print("SUCCESS! cuDNN ReLU worked!")
                        # Verify result
                        expected = cp.maximum(x_data, 0)
                        if cp.allclose(y_data, expected, rtol=1e-5):
                            print("Result is correct!")
                        else:
                            print("Result mismatch - data layout issue")
                    else:
                        print(f"FAILED with error {result}")
                        print("This is the real issue!")
                
                cudnn.cudnnDestroyTensorDescriptor(x_desc)
                cudnn.cudnnDestroyTensorDescriptor(y_desc)
            
            cudnn.cudnnDestroyActivationDescriptor(act_desc)
    
    cudnn.cudnnDestroy(handle)
