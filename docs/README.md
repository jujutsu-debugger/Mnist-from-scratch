# Optimization Notes

These are the working notes written *while* optimizing the CuPy implementation, kept as they were
rather than rewritten after the fact. They contradict each other in places — an early document
predicts custom kernels will give a 1.5–2× speedup, a later one measures that they made things
slower. That progression is the point; it's why they're preserved instead of collapsed into a
single tidy summary.

For the conclusions rather than the process, read the
[main README](../README.md) and [`FINAL_PERFORMANCE_SUMMARY.md`](FINAL_PERFORMANCE_SUMMARY.md).

> **Heads up:** performance figures drift between documents because they were written at different
> points in the campaign (212 s → 102 s as the work progressed). Each is accurate as of its own
> writing. The committed benchmark data in `cupy_timing.json` / `pytorch_timing.json` is the
> authoritative final measurement.

---

## Reading order

### 1. Establishing the baseline

| Document | What's in it |
| --- | --- |
| [`OPTIMIZATION_ANALYSIS.md`](OPTIMIZATION_ANALYSIS.md) | First full audit of the naive CuPy port at 212 s. Line-by-line bottleneck hunt. |
| [`PERFORMANCE_ANALYSIS.md`](PERFORMANCE_ANALYSIS.md) | Follow-up analysis after the first round of fixes landed. |

### 2. Optimizations that worked

| Document | What's in it |
| --- | --- |
| [`OPTIMIZATIONS_IMPLEMENTED.md`](OPTIMIZATIONS_IMPLEMENTED.md) | The first round: float32, `matmul` over `.dot()`, in-place updates. |
| [`ADVANCED_OPTIMIZATIONS.md`](ADVANCED_OPTIMIZATIONS.md) | Plan for the second round while still 6.3× behind. |
| [`ADVANCED_OPTIMIZATIONS_IMPLEMENTED.md`](ADVANCED_OPTIMIZATIONS_IMPLEMENTED.md) | Eliminating the one-hot matrix and pre-allocating every buffer — the biggest real win. |
| [`SYNCHRONIZATION_FIX.md`](SYNCHRONIZATION_FIX.md) | Tracking down a stray `print()` that was forcing a GPU sync every iteration. |

### 3. Custom CUDA kernels — the expensive lesson

| Document | What's in it |
| --- | --- |
| [`CUSTOM_KERNEL_IMPLEMENTATION.md`](CUSTOM_KERNEL_IMPLEMENTATION.md) | Design of the fused bias+ReLU and softmax `RawKernel`s. |
| [`CUSTOM_KERNELS_IMPLEMENTED.md`](CUSTOM_KERNELS_IMPLEMENTED.md) | What actually got built and wired in. |
| [`KERNEL_OPTIMIZATION_NOTES.md`](KERNEL_OPTIMIZATION_NOTES.md) | Tiling, shared memory, vectorized loads, Tensor Cores — where a kernel rewrite would have to go. |
| [`KERNEL_PERFORMANCE_ISSUE.md`](KERNEL_PERFORMANCE_ISSUE.md) | First sign something was wrong: fast start, then back to baseline. |
| [`WHY_NO_SPEEDUP.md`](WHY_NO_SPEEDUP.md) | **The post-mortem.** Why kernel launch overhead beats fusion for cheap elementwise ops. |

### 4. Planning the next escalation

| Document | What's in it |
| --- | --- |
| [`PERFORMANCE_ROADMAP.md`](PERFORMANCE_ROADMAP.md) | Three-phase plan: direct cuBLAS → cuDNN → full fusion. |
| [`FINAL_OPTIMIZATION_PLAN.md`](FINAL_OPTIMIZATION_PLAN.md) | Narrowed plan once the gap was down to 2.75×. |
| [`IMPLEMENTATION_STEPS.md`](IMPLEMENTATION_STEPS.md) | Concrete step-by-step for the cuBLAS attempt. |

### 5. cuDNN — built, never ran

| Document | What's in it |
| --- | --- |
| [`CUDNN_INTEGRATION_GUIDE.md`](CUDNN_INTEGRATION_GUIDE.md) | Background on what cuDNN provides and why it should have helped. |
| [`CUDNN_INTEGRATION_PLAN.md`](CUDNN_INTEGRATION_PLAN.md) | The plan, with optimistic targets. |
| [`CUDNN_IMPLEMENTATION_COMPLETE.md`](CUDNN_IMPLEMENTATION_COMPLETE.md) | The ctypes binding, finished and wired up with fallbacks. |
| [`CUDNN_ERROR_ANALYSIS.md`](CUDNN_ERROR_ANALYSIS.md) | **Debugging error 5000.** Every descriptor call succeeds; execution fails on cuDNN 9.14. |
| [`CUDNN_STATUS.md`](CUDNN_STATUS.md) | Where it was left, and the call to stop: the transpose cost would likely have eaten the gain. |

### 6. Conclusion

| Document | What's in it |
| --- | --- |
| [`FINAL_PERFORMANCE_SUMMARY.md`](FINAL_PERFORMANCE_SUMMARY.md) | **Read this one.** 2.1× self-improvement, 2.8× residual gap, and an honest accounting of why the rest isn't reachable from here. |
