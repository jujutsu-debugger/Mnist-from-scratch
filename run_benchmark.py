"""
Master script to run both benchmarks and generate comparison plot.
Run this script to execute both implementations and create the comparison graph.
"""
import subprocess
import sys
import os

print("=" * 60)
print("Running Benchmark Comparison: CuPy vs PyTorch")
print("=" * 60)

# Step 1: Run CuPy implementation
print("\n[1/3] Running CuPy implementation (main.py)...")
print("-" * 60)
try:
    result = subprocess.run([sys.executable, "main.py"], 
                          capture_output=False, 
                          text=True)
    if result.returncode == 0:
        print("\n✓ CuPy implementation completed successfully")
    else:
        print(f"\n✗ CuPy implementation failed with return code {result.returncode}")
except Exception as e:
    print(f"\n✗ Error running CuPy implementation: {e}")

# Step 2: Run PyTorch implementation
print("\n[2/3] Running PyTorch implementation (train_pytorch.py)...")
print("-" * 60)
try:
    result = subprocess.run([sys.executable, "train_pytorch.py"], 
                          capture_output=False, 
                          text=True)
    if result.returncode == 0:
        print("\n✓ PyTorch implementation completed successfully")
    else:
        print(f"\n✗ PyTorch implementation failed with return code {result.returncode}")
except Exception as e:
    print(f"\n✗ Error running PyTorch implementation: {e}")

# Step 3: Generate comparison plot
print("\n[3/3] Generating comparison plot...")
print("-" * 60)
try:
    result = subprocess.run([sys.executable, "plot_benchmark.py"], 
                          capture_output=False, 
                          text=True)
    if result.returncode == 0:
        print("\n✓ Comparison plot generated successfully")
    else:
        print(f"\n✗ Plot generation failed with return code {result.returncode}")
except Exception as e:
    print(f"\n✗ Error generating plot: {e}")

print("\n" + "=" * 60)
print("Benchmark comparison complete!")
print("=" * 60)
print("\nCheck the following files:")
print("  - cupy_timing.json: CuPy timing data")
print("  - pytorch_timing.json: PyTorch timing data")
print("  - benchmark_comparison.png: Comparison graph")
print("\nTo view the plot again, run: python plot_benchmark.py")

