from utils import Model, enable_custom_kernels, disable_custom_kernels
import pandas as pd
import cupy as np
import cupy as cp
import json
import os
import time

# Read layer configuration from JSON file
hidden_layer_sizes = None
config_file = 'layer_config.json'
if os.path.exists(config_file):
    try:
        with open(config_file, 'r') as f:
            config = json.load(f)
            if 'hidden_layer_sizes' in config and config['hidden_layer_sizes']:
                # Convert string keys to integers
                hidden_layer_sizes = {int(k): v for k, v in config['hidden_layer_sizes'].items()}
    except (json.JSONDecodeError, KeyError, ValueError) as e:
        print(f"Warning: Could not read {config_file}: {e}. Using default layer sizes.")
        hidden_layer_sizes = None

# Load data
data = pd.read_csv('train.csv')
data = np.array(data)
m, n = data.shape
np.random.shuffle(data) # shuffle before splitting into dev and training sets

data_dev = data[0:1000].T
Y_dev = data_dev[0]
X_dev = data_dev[1:n]
X_dev = X_dev / 255.

data_train = data[1000:m].T
Y_train = data_train[0]
X_train = data_train[1:n]
X_train = X_train / 255.
_,m_train = X_train.shape

# ============================================================================
# Benchmark: Compare performance with and without custom kernels
# ============================================================================
print("=" * 70)
print("BENCHMARK: Custom Kernels vs CuPy Built-ins")
print("=" * 70)

# Warmup runs
print("\nWarming up GPU...")
warmup_model = Model(num_layers=5, hidden_layer_sizes=hidden_layer_sizes)
for _ in range(5):
    warmup_model.MLops.forward_pass(X_train)
    deltas = warmup_model.MLops.backward_pass(Y_train, X_train, m_train)
    warmup_model.MLops.Params.update_params(deltas, 0.1)
cp.cuda.Stream.null.synchronize()
del warmup_model

# Benchmark 1: WITHOUT custom kernels (default - CuPy built-ins)
print("\n[1/2] Benchmarking WITHOUT custom kernels (CuPy built-ins)...")
disable_custom_kernels()
model_no_kernels = Model(num_layers=5, hidden_layer_sizes=hidden_layer_sizes)
results_no_kernels = model_no_kernels.train(
    X_train, Y_train, m_train, alpha=0.1, 
    iterations=500, print_every=500, benchmark_mode=True
)

# Benchmark 2: WITH custom kernels (if available)
print("\n[2/2] Benchmarking WITH custom kernels...")
kernel_enabled = enable_custom_kernels()
if kernel_enabled:
    model_with_kernels = Model(num_layers=5, hidden_layer_sizes=hidden_layer_sizes)
    results_with_kernels = model_with_kernels.train(
        X_train, Y_train, m_train, alpha=0.1, 
        iterations=500, print_every=500, benchmark_mode=True
    )
else:
    print("  ⚠ Custom kernels not available (custom_kernels.py not found or compilation failed)")
    results_with_kernels = None

# ============================================================================
# Display Benchmark Results
# ============================================================================
print("\n" + "=" * 70)
print("BENCHMARK RESULTS")
print("=" * 70)

print(f"\n{'Metric':<30} {'Without Kernels':<20} {'With Kernels':<20} {'Difference':<15}")
print("-" * 85)

# Format results
def format_time(t):
    if t < 0.001:
        return f"{t*1e6:.2f} µs"
    elif t < 1:
        return f"{t*1000:.2f} ms"
    else:
        return f"{t:.2f} s"

def format_rate(rate):
    return f"{rate:.2f} it/s"

# Without kernels results
no_kernels_time = results_no_kernels['total_time']
no_kernels_avg = results_no_kernels['avg_time_per_iter']
no_kernels_rate = results_no_kernels['iterations_per_sec']

print(f"{'Total Time':<30} {format_time(no_kernels_time):<20} ", end="")

if results_with_kernels:
    with_kernels_time = results_with_kernels['total_time']
    with_kernels_avg = results_with_kernels['avg_time_per_iter']
    with_kernels_rate = results_with_kernels['iterations_per_sec']
    
    time_diff = ((with_kernels_time - no_kernels_time) / no_kernels_time) * 100
    print(f"{format_time(with_kernels_time):<20} {time_diff:+.2f}%")
    
    print(f"{'Avg Time per Iteration':<30} {format_time(no_kernels_avg):<20} {format_time(with_kernels_avg):<20} ", end="")
    iter_diff = ((with_kernels_avg - no_kernels_avg) / no_kernels_avg) * 100
    print(f"{iter_diff:+.2f}%")
    
    print(f"{'Iterations per Second':<30} {format_rate(no_kernels_rate):<20} {format_rate(with_kernels_rate):<20} ", end="")
    rate_diff = ((with_kernels_rate - no_kernels_rate) / no_kernels_rate) * 100
    print(f"{rate_diff:+.2f}%")
    
    # Overall verdict
    print("\n" + "-" * 85)
    if time_diff > 5:
        verdict = "⚠️  Custom kernels ADDED OVERHEAD"
        recommendation = "Recommendation: Keep kernels DISABLED (use CuPy built-ins)"
    elif time_diff < -5:
        verdict = "✅ Custom kernels PROVIDED SPEEDUP"
        recommendation = "Recommendation: Keep kernels ENABLED"
    else:
        verdict = "➖ Custom kernels NO SIGNIFICANT DIFFERENCE"
        recommendation = "Recommendation: Use CuPy built-ins (less complexity)"
    
    print(f"\nVERDICT: {verdict}")
    print(f"{recommendation}")
else:
    print("N/A (kernels not available)")
    print(f"{'Avg Time per Iteration':<30} {format_time(no_kernels_avg):<20} N/A")
    print(f"{'Iterations per Second':<30} {format_rate(no_kernels_rate):<20} N/A")
    print("\n⚠️  Custom kernels not available for comparison")

print("\n" + "=" * 70)

# ============================================================================
# Run actual training with optimal configuration
# ============================================================================
print("\nRunning full training with optimal configuration...")
# Use default (no kernels) as it's typically better
disable_custom_kernels()
model = Model(num_layers=5, hidden_layer_sizes=hidden_layer_sizes)
model.train(X_train, Y_train, m_train, alpha=0.1, iterations=2000, print_every=2000)
model.test(X_dev, Y_dev)
model.save_params('params.pkl')