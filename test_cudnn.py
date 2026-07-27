"""
Test script to verify cuDNN is being used (not fallback)
"""
import cupy as cp
import cupy as np
from cudnn_wrapper import is_cudnn_available, get_cudnn_wrapper

print("=" * 70)
print("cuDNN Usage Verification Test")
print("=" * 70)

# Check if cuDNN is available
print(f"\n1. cuDNN Library Available: {is_cudnn_available()}")

if is_cudnn_available():
    print("\n2. Attempting to create cuDNN wrapper...")
    try:
        wrapper = get_cudnn_wrapper()
        if wrapper is not None:
            print("   [OK] cuDNN wrapper created successfully")
            
            # Test ReLU
            print("\n3. Testing ReLU operation...")
            x = cp.random.randn(10, 100).astype(cp.float32)
            y = cp.empty_like(x)
            
            # This should print whether cuDNN or fallback is used
            wrapper.relu_forward(x, y)
            
            # Verify result
            expected = cp.maximum(x, 0)
            if cp.allclose(y, expected, rtol=1e-5):
                print("   [OK] ReLU result is correct")
            else:
                print("   [WARN] ReLU result mismatch - cuDNN may have layout issues")
            
            # Test Softmax
            print("\n4. Testing Softmax operation...")
            x = cp.random.randn(10, 100).astype(cp.float32)
            y = cp.empty_like(x)
            
            # This should print whether cuDNN or fallback is used
            wrapper.softmax_forward(x, y)
            
            # Verify result (softmax should sum to 1 per column)
            col_sums = cp.sum(y, axis=0)
            if cp.allclose(col_sums, 1.0, rtol=1e-5):
                print("   [OK] Softmax result is correct (sums to 1)")
            else:
                print(f"   [WARN] Softmax result incorrect - sums: min={col_sums.min():.6f}, max={col_sums.max():.6f}")
            
            print("\n" + "=" * 70)
            print("SUMMARY:")
            print("  - Check the messages above for ✅ (cuDNN used) or ⚠️ (fallback)")
            print("  - If you see '[OK] cuDNN ReLU is being used' -> cuDNN is working!")
            print("  - If you see '[WARN] using CuPy fallback' -> cuDNN failed, using CuPy")
            print("=" * 70)
            
        else:
            print("   [WARN] cuDNN wrapper is None - fallback will be used")
    except Exception as e:
        print(f"   [ERROR] Error creating wrapper: {e}")
        print("   [WARN] Fallback to CuPy will be used")
else:
    print("\n2. cuDNN library not found - cannot test")
    print("   ℹ️  The code will use CuPy operations (fallback)")

print("\nTo verify during training, run: python main.py")
print("Look for messages like:")
print("  [OK] cuDNN ReLU is being used")
print("  [OK] cuDNN Softmax is being used")
print("  [WARN] cuDNN ReLU failed, using CuPy fallback")
