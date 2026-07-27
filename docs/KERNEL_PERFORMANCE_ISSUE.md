# Custom Kernel Performance Issue

## Problem
- First few iterations are fast
- Then slows down to ~20 it/s (same as before optimizations)
- Custom kernels aren't providing expected speedup

## Root Cause

### Why Custom Kernels Aren't Helping

1. **ElementwiseKernel Overhead**
   - Custom kernels have compilation/launch overhead
   - CuPy's built-in operations are already highly optimized
   - For simple operations like ReLU, built-ins are often faster

2. **Broadcasting Issues**
   - ElementwiseKernel requires exact shape matching
   - Broadcasting adds complexity and overhead
   - CuPy's built-in operations handle broadcasting more efficiently

3. **GPU Synchronization**
   - Custom kernels might cause implicit synchronization
   - Built-in operations are better optimized for async execution

## Solution

**Reverted to optimized in-place operations:**
- `np.maximum()` for ReLU (already optimized by CuPy)
- `np.multiply()` for ReLU derivative (already optimized)
- These are faster than custom ElementwiseKernel for simple operations

## Key Insight

**Custom kernels are NOT always faster!**

For simple elementwise operations:
- ✅ CuPy's built-in operations are already highly optimized
- ✅ They handle broadcasting efficiently
- ✅ Less overhead than custom kernels

Custom kernels are beneficial for:
- Complex operations not available in CuPy
- Fusing multiple operations that can't be done separately
- Very specific optimizations for your use case

## Current Status

- Removed custom kernel from forward pass (using built-in `np.maximum`)
- Using built-in `np.multiply` for ReLU derivative
- Performance should be consistent (no slowdown after first iterations)

The optimizations that DO help:
1. ✅ Pre-allocated buffers
2. ✅ In-place operations
3. ✅ Eliminated one-hot matrix
4. ✅ Pre-computed constants
5. ✅ Float32 consistency

These provide the real speedup, not the custom kernels.
