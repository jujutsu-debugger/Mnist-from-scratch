"""
cuDNN Integration for Neural Network Operations
This provides Python bindings to cuDNN for optimized activations
"""
import cupy as cp
import cupy as np
import ctypes
from ctypes import c_void_p, c_int, c_float, c_double, POINTER, byref, c_size_t
import platform

# Try to load cuDNN library
_cudnn_available = False
_cudnn_lib = None
_cudnn_handle = None

# cuDNN constants - these are the standard values from cuDNN headers
# Most versions use these, but we'll try to detect version if possible
# Standard values (works for cuDNN 7.x, 8.x, 9.x):
CUDNN_DATA_FLOAT = 0
CUDNN_TENSOR_NCHW = 0
CUDNN_ACTIVATION_RELU = 0
CUDNN_SOFTMAX_FAST = 0
CUDNN_SOFTMAX_ACCURATE = 1
CUDNN_SOFTMAX_MODE_INSTANCE = 0
CUDNN_SOFTMAX_MODE_CHANNEL = 1

try:
    if platform.system() == 'Windows':
        # Try different cuDNN versions
        for dll_name in ['cudnn64_8.dll', 'cudnn64_9.dll', 'cudnn.dll']:
            try:
                _cudnn_lib = ctypes.CDLL(dll_name)
                _cudnn_available = True
                break
            except OSError:
                continue
    else:
        # Linux
        for so_name in ['libcudnn.so.8', 'libcudnn.so.9', 'libcudnn.so']:
            try:
                _cudnn_lib = ctypes.CDLL(so_name)
                _cudnn_available = True
                break
            except OSError:
                continue
    
    if _cudnn_available:
        # Define function signatures
        _cudnn_lib.cudnnCreate.argtypes = [POINTER(c_void_p)]
        _cudnn_lib.cudnnCreate.restype = c_int
        
        _cudnn_lib.cudnnDestroy.argtypes = [c_void_p]
        _cudnn_lib.cudnnDestroy.restype = c_int
        
        _cudnn_lib.cudnnCreateTensorDescriptor.argtypes = [POINTER(c_void_p)]
        _cudnn_lib.cudnnCreateTensorDescriptor.restype = c_int
        
        _cudnn_lib.cudnnDestroyTensorDescriptor.argtypes = [c_void_p]
        _cudnn_lib.cudnnDestroyTensorDescriptor.restype = c_int
        
        # Correct signature: cudnnSetTensor4dDescriptor(tensorDesc, format, dataType, n, c, h, w)
        # This takes 7 parameters: descriptor + 6 ints (format, dataType, n, c, h, w)
        _cudnn_lib.cudnnSetTensor4dDescriptor.argtypes = [
            c_void_p, c_int, c_int, c_int, c_int, c_int, c_int
        ]
        _cudnn_lib.cudnnSetTensor4dDescriptor.restype = c_int
        
        # Use Ex version for custom strides
        _cudnn_lib.cudnnSetTensor4dDescriptorEx.argtypes = [
            c_void_p, c_int, c_int, c_int, c_int, c_int, c_int, c_int, c_int, c_int
        ]
        _cudnn_lib.cudnnSetTensor4dDescriptorEx.restype = c_int
        
        # Try ND descriptor API (more flexible, might work better with cuDNN 9.x)
        try:
            _cudnn_lib.cudnnSetTensorNdDescriptor.argtypes = [
                c_void_p, c_int, c_int, POINTER(c_int), POINTER(c_int)
            ]
            _cudnn_lib.cudnnSetTensorNdDescriptor.restype = c_int
        except AttributeError:
            pass
        
        _cudnn_lib.cudnnCreateActivationDescriptor.argtypes = [POINTER(c_void_p)]
        _cudnn_lib.cudnnCreateActivationDescriptor.restype = c_int
        
        _cudnn_lib.cudnnDestroyActivationDescriptor.argtypes = [c_void_p]
        _cudnn_lib.cudnnDestroyActivationDescriptor.restype = c_int
        
        # cudnnSetActivationDescriptor(actDesc, mode, reluNanOpt, coef)
        # For ReLU: mode=CUDNN_ACTIVATION_RELU, reluNanOpt=0, coef=0.0
        _cudnn_lib.cudnnSetActivationDescriptor.argtypes = [
            c_void_p, c_int, c_int, c_double
        ]
        _cudnn_lib.cudnnSetActivationDescriptor.restype = c_int
        
        _cudnn_lib.cudnnActivationForward.argtypes = [
            c_void_p, c_void_p, POINTER(c_float), c_void_p, c_void_p,
            POINTER(c_float), c_void_p, c_void_p
        ]
        _cudnn_lib.cudnnActivationForward.restype = c_int
        
        _cudnn_lib.cudnnSoftmaxForward.argtypes = [
            c_void_p, c_int, c_int, POINTER(c_float), c_void_p, c_void_p,
            POINTER(c_float), c_void_p, c_void_p
        ]
        _cudnn_lib.cudnnSoftmaxForward.restype = c_int
        
        # Set stream for cuDNN (might be needed)
        try:
            _cudnn_lib.cudnnSetStream.argtypes = [c_void_p, c_void_p]
            _cudnn_lib.cudnnSetStream.restype = c_int
            # Set to default stream (NULL)
            _cudnn_lib.cudnnSetStream(_cudnn_handle, None)
        except AttributeError:
            # Function might not exist in all versions
            pass
        
        # Try to get cuDNN version (for debugging)
        try:
            _cudnn_lib.cudnnGetVersion.argtypes = []
            _cudnn_lib.cudnnGetVersion.restype = c_size_t
            cudnn_version = _cudnn_lib.cudnnGetVersion()
            print(f"cuDNN version detected: {cudnn_version}")
            # cuDNN version helps determine correct constants
            # Version format: major * 1000 + minor * 100 + patch
            # e.g., 8900 = 8.9.0
        except AttributeError:
            # Function might not exist in all versions
            print("Could not detect cuDNN version (cudnnGetVersion not available)")
        except Exception as e:
            print(f"Could not detect cuDNN version: {e}")
        
        # Set stream function (if available)
        try:
            _cudnn_lib.cudnnSetStream.argtypes = [c_void_p, c_void_p]
            _cudnn_lib.cudnnSetStream.restype = c_int
        except AttributeError:
            pass
        
        # Create cuDNN handle
        # Note: Handle should be created after CUDA context is initialized
        # CuPy initializes CUDA context on import, so this should be fine
        _cudnn_handle = c_void_p()
        result = _cudnn_lib.cudnnCreate(byref(_cudnn_handle))
        if result != 0:
            print(f"Warning: cuDNN initialization failed with error {result}")
            _cudnn_available = False
            _cudnn_handle = None
        else:
            print("cuDNN initialized successfully")
            # Set to default stream (NULL = default stream)
            try:
                if hasattr(_cudnn_lib, 'cudnnSetStream'):
                    # Get default CUDA stream (NULL pointer)
                    import cupy.cuda.runtime as cuda_runtime
                    default_stream = c_void_p(None)  # NULL stream
                    stream_result = _cudnn_lib.cudnnSetStream(_cudnn_handle, default_stream)
                    if stream_result != 0:
                        print(f"Warning: Failed to set cuDNN stream: {stream_result}")
            except Exception as e:
                print(f"Warning: Could not set cuDNN stream: {e}")
            
except Exception as e:
    print(f"Warning: Could not load cuDNN library: {e}")
    print("cuDNN integration will not be available - using CuPy operations")
    _cudnn_available = False


class CUDNNWrapper:
    """Wrapper for cuDNN operations"""
    
    def __init__(self):
        if not _cudnn_available:
            raise RuntimeError("cuDNN is not available")
        self.handle = _cudnn_handle
        # Cache descriptors to avoid repeated creation
        self._relu_act_desc = None
        self._softmax_desc_cache = {}
        
        # Ensure CUDA context is current and set stream
        import cupy.cuda.runtime as cuda_runtime
        cuda_runtime.deviceSynchronize()
        try:
            _cudnn_lib.cudnnSetStream(self.handle, None)
        except:
            pass
    
    def _get_relu_activation_desc(self):
        """Get or create ReLU activation descriptor"""
        if self._relu_act_desc is None:
            act_desc = c_void_p()
            result = _cudnn_lib.cudnnCreateActivationDescriptor(byref(act_desc))
            if result != 0:
                raise RuntimeError(f"Failed to create activation descriptor: {result}")
            
            # Set activation descriptor: mode, reluNanOpt, coef
            # For ReLU: mode=CUDNN_ACTIVATION_RELU, reluNanOpt=0 (CUDNN_NOT_PROPAGATE_NAN), coef=0.0
            result = _cudnn_lib.cudnnSetActivationDescriptor(
                act_desc, CUDNN_ACTIVATION_RELU, 0, 0.0
            )
            if result != 0:
                _cudnn_lib.cudnnDestroyActivationDescriptor(act_desc)
                raise RuntimeError(f"Failed to set activation descriptor: {result}")
            
            self._relu_act_desc = act_desc
        return self._relu_act_desc
    
    def relu_forward(self, x, y):
        """
        ReLU activation using cuDNN
        
        Args:
            x: Input CuPy array [out_size, batch_size]
            y: Output CuPy array (pre-allocated, same shape as x)
        """
        if x.shape != y.shape:
            raise ValueError(f"Shape mismatch: x={x.shape}, y={y.shape}")
        
        out_size, batch_size = x.shape
        
        # Create tensor descriptors
        x_desc = c_void_p()
        y_desc = c_void_p()
        
        try:
            _cudnn_lib.cudnnCreateTensorDescriptor(byref(x_desc))
            _cudnn_lib.cudnnCreateTensorDescriptor(byref(y_desc))
            
            # Transpose data to match cuDNN's expected NCHW layout
            # Our data: [out_size, batch_size] = [C, N]
            # cuDNN expects: [batch_size, out_size] = [N, C] for NCHW
            # Use contiguous transpose to ensure proper memory layout
            if not hasattr(self, '_x_relu_temp') or self._x_relu_temp.shape != (batch_size, out_size):
                self._x_relu_temp = cp.empty((batch_size, out_size), dtype=cp.float32)
            if not hasattr(self, '_y_relu_temp') or self._y_relu_temp.shape != (batch_size, out_size):
                self._y_relu_temp = cp.empty((batch_size, out_size), dtype=cp.float32)
            
            # Transpose and make contiguous
            cp.copyto(self._x_relu_temp, x.T)
            
            # Set tensor descriptors for NCHW format with explicit strides
            # [N, C, H, W] = [batch_size, out_size, 1, 1]
            # Our transposed data is [batch_size, out_size] in row-major (C-contiguous)
            # For NCHW format with row-major [N, C]: strides are [C, 1, C, C] = [out_size, 1, out_size, out_size]
            # Use Ex version to specify explicit strides
            try:
                # cudnnSetTensor4dDescriptorEx(desc, dataType, n, c, h, w, nStride, cStride, hStride, wStride)
                result_x = _cudnn_lib.cudnnSetTensor4dDescriptorEx(
                    x_desc, CUDNN_DATA_FLOAT,
                    batch_size, out_size, 1, 1,  # n, c, h, w
                    out_size, 1, out_size, out_size  # nStride, cStride, hStride, wStride
                )
                if result_x != 0:
                    raise RuntimeError(f"Failed to set x tensor descriptor (Ex): {result_x}")
                
                result_y = _cudnn_lib.cudnnSetTensor4dDescriptorEx(
                    y_desc, CUDNN_DATA_FLOAT,
                    batch_size, out_size, 1, 1,  # n, c, h, w
                    out_size, 1, out_size, out_size  # nStride, cStride, hStride, wStride
                )
                if result_y != 0:
                    raise RuntimeError(f"Failed to set y tensor descriptor (Ex): {result_y}")
            except AttributeError:
                # Fallback to standard descriptor if Ex version not available
                result_x = _cudnn_lib.cudnnSetTensor4dDescriptor(
                    x_desc, CUDNN_TENSOR_NCHW, CUDNN_DATA_FLOAT,
                    batch_size, out_size, 1, 1
                )
                if result_x != 0:
                    raise RuntimeError(f"Failed to set x tensor descriptor: {result_x}")
                
                result_y = _cudnn_lib.cudnnSetTensor4dDescriptor(
                    y_desc, CUDNN_TENSOR_NCHW, CUDNN_DATA_FLOAT,
                    batch_size, out_size, 1, 1
                )
                if result_y != 0:
                    raise RuntimeError(f"Failed to set y tensor descriptor: {result_y}")
            
            # Get activation descriptor
            act_desc = self._get_relu_activation_desc()
            
            # Call ReLU forward on transposed data
            alpha = c_float(1.0)
            beta = c_float(0.0)
            
            # Verify data pointers are valid
            if self._x_relu_temp.data.ptr == 0 or self._y_relu_temp.data.ptr == 0:
                raise RuntimeError("Invalid data pointers")
            
            # Debug: Check if handle is valid
            if self.handle.value is None or self.handle.value == 0:
                raise RuntimeError("Invalid cuDNN handle")
            
            # Ensure data is on the default stream and synchronized
            cp.cuda.Stream.null.synchronize()
            
            # Ensure handle is set to default stream
            try:
                if hasattr(_cudnn_lib, 'cudnnSetStream'):
                    default_stream = c_void_p(None)
                    _cudnn_lib.cudnnSetStream(self.handle, default_stream)
            except:
                pass
            
            # Call cuDNN activation forward
            # Signature: cudnnActivationForward(handle, activationDesc, alpha, xDesc, x, beta, yDesc, y)
            # Note: alpha and beta are pointers to floats, not floats themselves
            # The handle should be the actual c_void_p value, not the wrapper
            # CRITICAL: Ensure all pointers are valid and data is on GPU
            result = _cudnn_lib.cudnnActivationForward(
                self.handle, act_desc,
                byref(alpha), x_desc, self._x_relu_temp.data.ptr,
                byref(beta), y_desc, self._y_relu_temp.data.ptr
            )
            
            if result != 0:
                # Fallback to CuPy if cuDNN fails
                if not hasattr(self, '_relu_fallback_warned'):
                    print(f"[WARN] cuDNN ReLU failed (error {result}), using CuPy fallback")
                    print(f"[DEBUG] batch_size={batch_size}, out_size={out_size}")
                    print(f"[DEBUG] x_temp shape={self._x_relu_temp.shape}, ptr={self._x_relu_temp.data.ptr}")
                    self._relu_fallback_warned = True
                y[:] = cp.maximum(x, 0)
            else:
                # cuDNN succeeded - transpose result back
                y[:] = self._y_relu_temp.T
                if not hasattr(self, '_relu_cudnn_used'):
                    print("[OK] cuDNN ReLU is being used")
                    self._relu_cudnn_used = True
                
        except Exception as e:
            # Fallback to CuPy on any error
            if not hasattr(self, '_relu_exception_warned'):
                print(f"[WARN] cuDNN ReLU exception: {e}, using CuPy fallback")
                self._relu_exception_warned = True
            y[:] = cp.maximum(x, 0)
        finally:
            # Cleanup descriptors
            if x_desc.value:
                _cudnn_lib.cudnnDestroyTensorDescriptor(x_desc)
            if y_desc.value:
                _cudnn_lib.cudnnDestroyTensorDescriptor(y_desc)
        
        return y
    
    def softmax_forward(self, x, y):
        """
        Softmax activation using cuDNN
        
        Args:
            x: Input CuPy array [num_classes, batch_size]
            y: Output CuPy array (pre-allocated, same shape as x)
        """
        if x.shape != y.shape:
            raise ValueError(f"Shape mismatch: x={x.shape}, y={y.shape}")
        
        num_classes, batch_size = x.shape
        
        # Create tensor descriptors
        x_desc = c_void_p()
        y_desc = c_void_p()
        
        try:
            _cudnn_lib.cudnnCreateTensorDescriptor(byref(x_desc))
            _cudnn_lib.cudnnCreateTensorDescriptor(byref(y_desc))
            
            # Transpose data to match cuDNN's expected NCHW layout
            # Our data: [num_classes, batch_size] = [C, N]
            # cuDNN expects: [batch_size, num_classes] = [N, C] for NCHW
            # Use contiguous transpose to ensure proper memory layout
            if not hasattr(self, '_x_softmax_temp') or self._x_softmax_temp.shape != (batch_size, num_classes):
                self._x_softmax_temp = cp.empty((batch_size, num_classes), dtype=cp.float32)
            if not hasattr(self, '_y_softmax_temp') or self._y_softmax_temp.shape != (batch_size, num_classes):
                self._y_softmax_temp = cp.empty((batch_size, num_classes), dtype=cp.float32)
            
            # Transpose and make contiguous
            cp.copyto(self._x_softmax_temp, x.T)
            
            # Set tensor descriptors for NCHW format with explicit strides
            # [N, C, H, W] = [batch_size, num_classes, 1, 1]
            # Our transposed data is [batch_size, num_classes] in row-major (C-contiguous)
            # For NCHW format with row-major [N, C]: strides are [C, 1, C, C] = [num_classes, 1, num_classes, num_classes]
            try:
                result_x = _cudnn_lib.cudnnSetTensor4dDescriptorEx(
                    x_desc, CUDNN_DATA_FLOAT,
                    batch_size, num_classes, 1, 1,  # n, c, h, w
                    num_classes, 1, num_classes, num_classes  # nStride, cStride, hStride, wStride
                )
                if result_x != 0:
                    raise RuntimeError(f"Failed to set x tensor descriptor (Ex): {result_x}")
                
                result_y = _cudnn_lib.cudnnSetTensor4dDescriptorEx(
                    y_desc, CUDNN_DATA_FLOAT,
                    batch_size, num_classes, 1, 1,  # n, c, h, w
                    num_classes, 1, num_classes, num_classes  # nStride, cStride, hStride, wStride
                )
                if result_y != 0:
                    raise RuntimeError(f"Failed to set y tensor descriptor (Ex): {result_y}")
            except AttributeError:
                # Fallback to standard descriptor if Ex version not available
                result_x = _cudnn_lib.cudnnSetTensor4dDescriptor(
                    x_desc, CUDNN_TENSOR_NCHW, CUDNN_DATA_FLOAT,
                    batch_size, num_classes, 1, 1
                )
                if result_x != 0:
                    raise RuntimeError(f"Failed to set x tensor descriptor: {result_x}")
                
                result_y = _cudnn_lib.cudnnSetTensor4dDescriptor(
                    y_desc, CUDNN_TENSOR_NCHW, CUDNN_DATA_FLOAT,
                    batch_size, num_classes, 1, 1
                )
                if result_y != 0:
                    raise RuntimeError(f"Failed to set y tensor descriptor: {result_y}")
            
            # Call softmax forward on transposed data
            alpha = c_float(1.0)
            beta = c_float(0.0)
            
            # Verify data pointers are valid
            if self._x_softmax_temp.data.ptr == 0 or self._y_softmax_temp.data.ptr == 0:
                raise RuntimeError("Invalid data pointers")
            
            # Call cuDNN softmax forward
            # Signature: cudnnSoftmaxForward(handle, algo, mode, alpha, xDesc, x, beta, yDesc, y)
            result = _cudnn_lib.cudnnSoftmaxForward(
                self.handle, CUDNN_SOFTMAX_ACCURATE, CUDNN_SOFTMAX_MODE_CHANNEL,
                byref(alpha), x_desc, self._x_softmax_temp.data.ptr,
                byref(beta), y_desc, self._y_softmax_temp.data.ptr
            )
            
            if result != 0:
                # Fallback to CuPy softmax if cuDNN fails
                if not hasattr(self, '_softmax_fallback_warned'):
                    print(f"[WARN] cuDNN Softmax failed (error {result}), using CuPy fallback")
                    print(f"[DEBUG] batch_size={batch_size}, num_classes={num_classes}")
                    print(f"[DEBUG] x_temp shape={self._x_softmax_temp.shape}, ptr={self._x_softmax_temp.data.ptr}")
                    self._softmax_fallback_warned = True
                Z_max = cp.max(x, axis=0, keepdims=True)
                Z_shifted = x - Z_max
                exp_Z = cp.exp(Z_shifted)
                sum_exp = cp.sum(exp_Z, axis=0, keepdims=True)
                y[:] = exp_Z / sum_exp
            else:
                # cuDNN succeeded - transpose result back
                y[:] = self._y_softmax_temp.T
                if not hasattr(self, '_softmax_cudnn_used'):
                    print("[OK] cuDNN Softmax is being used")
                    self._softmax_cudnn_used = True
                
        except Exception as e:
            # Fallback to CuPy softmax on any error
            if not hasattr(self, '_softmax_exception_warned'):
                print(f"[WARN] cuDNN Softmax exception: {e}, using CuPy fallback")
                self._softmax_exception_warned = True
            Z_max = cp.max(x, axis=0, keepdims=True)
            Z_shifted = x - Z_max
            exp_Z = cp.exp(Z_shifted)
            sum_exp = cp.sum(exp_Z, axis=0, keepdims=True)
            y[:] = exp_Z / sum_exp
        finally:
            # Cleanup descriptors
            if x_desc.value:
                _cudnn_lib.cudnnDestroyTensorDescriptor(x_desc)
            if y_desc.value:
                _cudnn_lib.cudnnDestroyTensorDescriptor(y_desc)
        
        return y
    
    def __del__(self):
        if hasattr(self, '_relu_act_desc') and self._relu_act_desc:
            try:
                _cudnn_lib.cudnnDestroyActivationDescriptor(self._relu_act_desc)
            except:
                pass


def is_cudnn_available():
    """Check if cuDNN is available"""
    return _cudnn_available


def get_cudnn_wrapper():
    """Get cuDNN wrapper instance if available, None otherwise"""
    if _cudnn_available:
        try:
            return CUDNNWrapper()
        except Exception as e:
            print(f"Warning: Could not create cuDNN wrapper: {e}")
            return None
    return None
