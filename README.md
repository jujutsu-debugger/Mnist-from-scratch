# MNIST From Scratch — GPU Optimization Study

A hand-written neural network for MNIST with **no autograd and no framework**, taken from a NumPy
teaching example to a GPU implementation, then benchmarked head-to-head against an equivalent
PyTorch model — with every optimization attempt, and every failure, written down.

The interesting result isn't the final number. It's *why* a carefully hand-tuned CuPy
implementation still lands ~2.9× behind PyTorch, and what it takes to find that out.

---

## Origin & credit

This project started as a port of **[Simple MNIST NN from scratch (numpy, no TF/Keras)](https://www.kaggle.com/code/wwsalmon/simple-mnist-nn-from-scratch-numpy-no-tf-keras)**
by **Samson Zhang**, who also recorded an excellent [walkthrough of the underlying math](https://youtu.be/w8yWXqWQYmU).
His original notebook is a two-layer network in pure NumPy, and it is the reason this repo exists.

That notebook is preserved **unmodified** at
[`notebooks/simple-mnist-nn-from-scratch-numpy-no-tf-keras.ipynb`](notebooks/simple-mnist-nn-from-scratch-numpy-no-tf-keras.ipynb)
so the starting point is always visible next to what it grew into.

**Everything else in this repository is my own work on top of that foundation:**

| Original notebook | This repository |
| --- | --- |
| Fixed 2-layer network | Configurable N-layer network with architecture validation |
| Pure NumPy, CPU only | CuPy / CUDA, with pre-allocated device buffers throughout |
| Straightforward implementation | Buffer reuse, in-place ops, one-hot elimination, float32 pipeline |
| — | Hand-written CUDA kernels (`RawKernel`) for fused bias+ReLU and softmax |
| — | Direct cuBLAS and ctypes cuDNN integration attempts |
| — | A matched PyTorch implementation for apples-to-apples benchmarking |
| — | Timing harness, comparison plots, and 20 documents of analysis |

---

## Timeline

- **2022** — Original work. Followed Samson Zhang's notebook, then rewrote it as a configurable
  multi-layer network to actually understand backprop rather than copy it.
- **2025** — Major rework. Ported the whole thing to CuPy, built the PyTorch reference
  implementation, and ran the optimization campaign documented in [`docs/`](docs/) — custom CUDA
  kernels, direct cuBLAS, and a ctypes binding to cuDNN.
- **2026** — Cleaned up and published here, results and dead ends intact.

---

## Results

2000 full-batch iterations over 41,000 MNIST samples, identical hyperparameters
(SGD, lr = 0.1), measured on the same GPU. Raw per-iteration timings are committed in
[`cupy_timing.json`](cupy_timing.json) and [`pytorch_timing.json`](pytorch_timing.json).

| Implementation | Total time | Per iteration | Throughput |
| --- | ---: | ---: | ---: |
| CuPy — first working port | 212.4 s | 106.2 ms | ~9 it/s |
| **CuPy — after optimization** | **105.4 s** | **52.7 ms** | **~19 it/s** |
| PyTorch (reference) | 35.9 s | 18.0 ms | ~55 it/s |

**2.0× faster than where the port started. Still 2.9× behind PyTorch.**

Run [`plot_benchmark.py`](plot_benchmark.py) to regenerate the cumulative-time comparison chart.

---

## What actually moved the needle

Ranked by measured impact, not by how clever they sounded:

1. **Eliminating the one-hot matrix.** The backward pass allocated a full
   `(10, 41000)` one-hot matrix every single iteration. Replacing it with direct scatter
   indexing — `dZ[labels, batch_indices] -= 1.0` — removed a per-iteration allocation
   and a full matrix subtraction.
2. **Pre-allocated device buffers everywhere.** Every intermediate `Z`, `A`, `dW` and `dB`
   is allocated once and reused via `out=` kwargs. No allocation happens in the hot loop.
3. **Killing hidden synchronization points.** A single leftover `print(predictions, Y)` inside
   `get_accuracy` forced a GPU→CPU transfer every iteration, silently serializing the whole
   pipeline. Accuracy is now only materialized when it is actually printed.
4. **float32 end to end.** The original ran in float64, which halves effective memory bandwidth
   on consumer GPUs for no benefit at this precision.
5. **In-place parameter updates and pre-computed `1/m`.** Small, but free.

## What didn't work — and why

This is the part I'd have wanted to read before starting.

**Custom CUDA kernels made it slower.** I hand-wrote a fused bias+ReLU kernel to collapse three
kernel launches into one. It lost to CuPy's built-ins. Kernel launch overhead is roughly 1–5 µs;
the elementwise work being fused takes less than that. Fusion only pays when the fused work is
big enough to amortize the launch. They're kept in [`custom_kernels.py`](custom_kernels.py),
disabled by default, and [`main.py`](main.py) A/B-benchmarks them so the result is reproducible
rather than asserted. See [`docs/WHY_NO_SPEEDUP.md`](docs/WHY_NO_SPEEDUP.md).

**Direct cuBLAS was a dead end.** The premise — that bypassing CuPy's Python layer would recover
meaningful time — didn't survive contact with a profiler. CuPy already dispatches to cuBLAS, and
the Python overhead isn't where the time goes. [`cublas_optimized.py`](cublas_optimized.py) is
left in place as an honest record; its `gemm` falls through to `cp.matmul`.

**cuDNN never ran.** [`cudnn_wrapper.py`](cudnn_wrapper.py) is a complete ctypes binding —
handle creation, tensor descriptors, activation descriptors, all succeed. Then
`cudnnActivationForward` returns **error 5000 (`CUDNN_STATUS_EXECUTION_FAILED`)** on cuDNN 9.14,
and so does `cudnnSoftmaxForward`. The `test_cudnn_*.py` scripts are the diagnostic ladder built
to isolate it. It's wrapped in a fallback that silently drops back to CuPy, so it costs nothing
at runtime. Even solved, it likely wouldn't have paid: cuDNN wants `[N, C]` and this network
stores `[C, N]`, so every call would eat a transpose.
See [`docs/CUDNN_ERROR_ANALYSIS.md`](docs/CUDNN_ERROR_ANALYSIS.md) and
[`docs/CUDNN_STATUS.md`](docs/CUDNN_STATUS.md).

**The conclusion I landed on:** the remaining 2.9× isn't recoverable at this level. PyTorch's
advantage is compiled, fused, autotuned kernels and years of cuDNN integration — not something
that gets closed by tightening Python. Knowing *where* the ceiling is turned out to be worth more
than the speedup would have been.

---

## The network

```
784 → 10 → 10 → 128 → 10 → 64 → 10
```

Layer widths come from [`layer_config.json`](layer_config.json); `Params._validate_architecture()`
verifies every layer transition chains correctly and raises with a readable diff if not.

- Hidden activations: ReLU. Output: softmax.
- Loss gradient computed directly as `dZ = A - onehot(Y)`, no autograd anywhere.
- Full-batch gradient descent — all 41,000 samples in one `784 × 41000` matrix per step.
- 1,000 samples held out as a dev set.

> **Note on accuracy:** this configuration is tuned to stress the *timing* path, not to maximize
> accuracy. The two 10-unit layers immediately after the 784-dim input are a hard information
> bottleneck — widening those is the first thing to change if you care about the score rather
> than the throughput.

---

## Setup

**Requires an NVIDIA GPU with CUDA.** Both implementations are GPU-only.

```bash
pip install -r requirements.txt
```

Match the CuPy wheel to your CUDA toolkit (`cupy-cuda12x` or `cupy-cuda11x`) and install the
CUDA build of PyTorch from [pytorch.org](https://pytorch.org/get-started/locally/).

### Get the data

`train.csv` is not committed — it's 73 MB of Kaggle-hosted data. Download it from the
[Digit Recognizer competition](https://www.kaggle.com/competitions/digit-recognizer/data) and
place `train.csv` in the repository root:

```bash
kaggle competitions download -c digit-recognizer -f train.csv
```

### Run it

```bash
python run_benchmark.py
```

That runs both implementations and generates the comparison plot. To run pieces individually:

```bash
python main.py
```

```bash
python train_pytorch.py
```

```bash
python plot_benchmark.py
```

---

## Repository layout

```
main.py               CuPy entry point — kernel A/B benchmark, then full training
utils.py              Core CuPy implementation: Params, MLops, Model
custom_kernels.py     Hand-written CUDA RawKernels (off by default)
cudnn_wrapper.py      ctypes cuDNN binding (loads, ops fail, falls back to CuPy)
cublas_optimized.py   Direct cuBLAS experiment
dummy.py              Early standalone Params class, kept from the 2022 version

pytorch_impl.py       Matched PyTorch model
train_pytorch.py      PyTorch entry point

run_benchmark.py      Runs both implementations, then plots
plot_benchmark.py     Cumulative-time comparison chart
test_cudnn_*.py       Diagnostic ladder used to isolate the cuDNN failure

layer_config.json     Hidden layer widths
cupy_timing.json      Committed CuPy benchmark run
pytorch_timing.json   Committed PyTorch benchmark run

docs/                 20 analysis documents from the optimization campaign
notebooks/            Samson Zhang's original notebook, unmodified
```

Start with [`docs/README.md`](docs/README.md) — it indexes the analysis documents in reading order.

---

## Known rough edges

Kept deliberately, and worth knowing before you read the numbers too closely:

- **`train()` overwrites `cupy_timing.json` on every call.** [`main.py`](main.py) trains three
  times (two benchmark runs, then the real one), so only the last run survives to disk.
- **Per-iteration timings are async-skewed.** The training loop deliberately doesn't
  `synchronize()` each step — doing so would distort throughput — so individual iteration
  timings are noisy. Only the totals are meaningful.
- **The two implementations don't build identical graphs.** `hidden_layer_sizes` is interpreted
  slightly differently on each side: CuPy builds `784→10→10→128→10→64→10`, PyTorch builds
  `784→10→128→10→64→10→10`. Same depth and parameter scale, so the timing comparison holds, but
  they aren't literally the same network.
- **[`train_pytorch.py`](train_pytorch.py) warm-starts** from `pytorch_params.pth` if present,
  while [`main.py`](main.py) always initializes fresh.
- **`params.pkl` contains pickled CuPy arrays**, so loading it requires a CUDA environment.

---

## License

[MIT](LICENSE).

The original notebook by Samson Zhang remains under its own terms, and the MNIST data is
distributed by Kaggle — neither is relicensed by this repository.
