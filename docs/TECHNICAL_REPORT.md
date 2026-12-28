# TensorTorch — Technical Report

**Author:** Pratham Gupta, IIT Gandhinagar

**Project:** Avalanche

## 1. Objective

TensorTorch explores the internal workings of modern deep learning
frameworks by implementing a reusable neural network library using NumPy.

The core implementation performs tensor computations, automatic
differentiation, optimization and model training without depending on
PyTorch or TensorFlow.

## 2. Implementation

The autograd engine constructs a dynamic computational graph and performs
reverse-mode automatic differentiation using reverse topological
traversal. Gradients from shared computational paths are accumulated,
while gradients of broadcasted tensors are reduced to their original
shapes.

The neural network interface provides trainable parameters, reusable
modules, sequential composition, linear layers and ReLU activation.
Cross-entropy uses numerically stable log-softmax based on the
log-sum-exp technique.

SGD with optional momentum and Adam are implemented independently.

Convolution is expressed as matrix multiplication using im2col.
The corresponding col2im operation accumulates overlapping input
gradients during backpropagation.

The framework additionally supports multi-head self-attention, causal
masking, gradient-free inference and computational graph visualization.

## 3. Experimental Methodology

MNIST and Fashion-MNIST were each divided into 55,000 training images,
5,000 validation images and 10,000 official test images.

Both models were trained for 15 epochs using Adam with a learning rate
of 0.001 and random seed 42.

The best checkpoint was selected using validation accuracy.

| Configuration | MNIST | Fashion-MNIST |
|---|---:|---:|
| Architecture | MLP | CNN |
| Parameters | 235,146 | 206,922 |
| Batch size | 256 | 128 |
| Best epoch | 8 | 14 |
| Test loss | 0.0692 | 0.2428 |

Separate PyTorch reference experiments used matching architectures,
initialization, dataset splits, optimizer settings and augmentation.

## 4. Accuracy Comparison

| Dataset | TensorTorch | PyTorch Reference | Difference |
|---|---:|---:|---:|
| MNIST | 98.00% | 97.91% | +0.09 percentage points |
| Fashion-MNIST | 91.95% | 91.47% | +0.48 percentage points |

TensorTorch exceeded both required accuracy thresholds.

The slightly higher accuracies are observations from a single seeded
experiment and do not establish general superiority over PyTorch.

With identical trained weights, both frameworks agreed on every class
prediction across the 20,000 test images. The maximum absolute logit
error was approximately 1.14e-5 on each dataset.

## 5. Performance Comparison

The controlled benchmark was performed on a Windows 11 Intel-based
laptop with four computational threads, five warm-up iterations and
fifteen measured repetitions.

| Operation | TensorTorch | PyTorch | Ratio |
|---|---:|---:|---:|
| MLP inference | 2.94 ms | 1.67 ms | 1.75x |
| MLP forward and loss | 3.38 ms | 2.36 ms | 1.44x |
| MLP backward | 5.54 ms | 2.98 ms | 1.86x |
| MLP optimizer | 4.58 ms | 2.64 ms | 1.73x |
| MLP training step | 13.90 ms | 7.92 ms | 1.76x |
| CNN inference | 163.31 ms | 12.06 ms | 13.54x |
| CNN forward and loss | 141.00 ms | 12.71 ms | 11.09x |
| CNN backward | 92.43 ms | 19.41 ms | 4.76x |
| CNN optimizer | 3.83 ms | 3.01 ms | 1.27x |
| CNN training step | 239.45 ms | 34.47 ms | 6.95x |

All times represent median batch execution times. Ratios indicate
TensorTorch time divided by PyTorch time.

The MLP benefits from NumPy's optimized matrix multiplication routines.
The larger CNN performance gap is consistent with explicit im2col
materialization, additional memory movement and the absence of
specialized convolution kernels. A dedicated profiler would be required
to quantify these individual contributions.

The original CNN training log contains unusually long durations in
epochs 10 and 13. Those records are preserved, but the interrupted
wall-clock duration is not used for the controlled speed comparison.

## 6. Validation

Correctness is evaluated using mathematical test cases, numerical
finite-difference checks and comparisons against PyTorch gradients.

Additional integration tests verify end-to-end optimization, convolution,
overlapping pooling windows, batched operations and attention masking.

## 7. Limitations and Conclusion

TensorTorch is a CPU-oriented educational framework. It does not
implement GPU execution, distributed training, specialized kernels or
the complete PyTorch API.

Despite these limitations, the project demonstrates that a compact
NumPy-based library can train practical neural networks, reproduce
reference predictions and achieve the required classification accuracy.

The experiments illustrate both the accessibility of fundamental deep
learning algorithms and the performance advantages of mature,
hardware-optimized frameworks.

## Experimental Artifacts

- [MNIST results](../results/mnist_summary.json)
- [Fashion-MNIST results](../results/fashion_mnist_summary.json)
- [MNIST PyTorch reference](../results/mnist_pytorch_summary.json)
- [Fashion-MNIST PyTorch reference](../results/fashion_mnist_pytorch_summary.json)
- [Controlled benchmark results](../results/pytorch_benchmark.json)
- [Accuracy comparison](../results/accuracy_comparison.png)
- [Performance comparison](../results/benchmark_performance.png)
