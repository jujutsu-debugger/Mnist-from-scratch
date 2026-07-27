import json
import matplotlib.pyplot as plt
import numpy as np

# Load timing data
try:
    with open('cupy_timing.json', 'r') as f:
        cupy_data = json.load(f)
    cupy_times = cupy_data['iteration_times']
    cupy_iterations = list(range(len(cupy_times)))
    print(f"Loaded CuPy timing data: {len(cupy_times)} iterations")
except FileNotFoundError:
    print("Warning: cupy_timing.json not found. Run main.py first.")
    cupy_times = []
    cupy_iterations = []

try:
    with open('pytorch_timing.json', 'r') as f:
        pytorch_data = json.load(f)
    pytorch_times = pytorch_data['iteration_times']
    pytorch_iterations = list(range(len(pytorch_times)))
    print(f"Loaded PyTorch timing data: {len(pytorch_times)} iterations")
except FileNotFoundError:
    print("Warning: pytorch_timing.json not found. Run train_pytorch.py first.")
    pytorch_times = []
    pytorch_iterations = []

# Create the plot
plt.figure(figsize=(12, 8))

if cupy_times:
    plt.plot(cupy_iterations, cupy_times, label='CuPy Implementation', linewidth=2, color='blue')
    print(f"CuPy - Total time: {cupy_times[-1]:.2f}s, Avg time per iteration: {cupy_times[-1]/len(cupy_times):.4f}s")

if pytorch_times:
    plt.plot(pytorch_iterations, pytorch_times, label='PyTorch Implementation', linewidth=2, color='red')
    print(f"PyTorch - Total time: {pytorch_times[-1]:.2f}s, Avg time per iteration: {pytorch_times[-1]/len(pytorch_times):.4f}s")

plt.xlabel('Iteration Number', fontsize=12)
plt.ylabel('Time from Start (seconds)', fontsize=12)
plt.title('Training Speed Comparison: CuPy vs PyTorch', fontsize=14, fontweight='bold')
plt.legend(fontsize=11)
plt.grid(True, alpha=0.3)
plt.tight_layout()

# Save the plot
plt.savefig('benchmark_comparison.png', dpi=300, bbox_inches='tight')
print("\nBenchmark plot saved to benchmark_comparison.png")

# Try to show the plot, but don't fail if it can't display
try:
    plt.show()
except Exception as e:
    print(f"Note: Could not display plot interactively: {e}")
    print("Plot has been saved to benchmark_comparison.png - you can open it manually.")

