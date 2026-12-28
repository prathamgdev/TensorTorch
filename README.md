# TensorTorch

A lightweight deep learning framework built from scratch using NumPy.

TensorTorch was developed for Project Avalanche to explore the
mathematical and computational foundations of deep learning frameworks,
from automatic differentiation to convolutional neural networks and
self-attention.

## Results

| Dataset | Required Accuracy | TensorTorch | PyTorch Reference |
|---|---:|---:|---:|
| MNIST | 97.00% | **98.00%** | 97.91% |
| Fashion-MNIST | 90.00% | **91.95%** | 91.47% |

Both required accuracy thresholds were exceeded using TensorTorch's
NumPy-based training engine.

![Accuracy comparison](results/accuracy_comparison.png)

## Features

- Reverse-mode automatic differentiation
- Dynamic computational graphs
- NumPy broadcasting and gradient accumulation
- Batched matrix multiplication
- Linear, ReLU and Sequential layers
- Numerically stable softmax and cross-entropy
- SGD, momentum and Adam optimizers
- Conv2D using im2col and col2im
- Max pooling and flattening
- Multi-head self-attention with causal masking
- Gradient-free inference
- Computational graph tracing and DOT export
- Numerical gradient checks and PyTorch parity tests

## Installation

Requires Python 3.11 or newer.

```bash
python -m pip install -e .
```

For testing:

```bash
python -m pip install -e ".[dev]"
```

For dataset loading, visualization and reference benchmarks:

```bash
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
python -m pip install matplotlib threadpoolctl
```

NumPy is the only external dependency of the core library.
PyTorch and torchvision are used outside the core for dataset loading,
verification and reference benchmarking.

## Automatic Differentiation

```python
from tensortorch import Tensor

x = Tensor(3.0, requires_grad=True)
y = x * x + 2 * x

y.backward()

print(y.data)  # 15.0
print(x.grad)  # 8.0
```

![Computational graph](results/computational_graph.png)

TensorTorch records operations in a dynamic computational graph and
propagates gradients through it in reverse topological order.

## Building Neural Networks

```python
from tensortorch import Tensor
from tensortorch.nn import Linear, ReLU, Sequential, CrossEntropyLoss
from tensortorch.optim import Adam

model = Sequential(
    Linear(2, 16),
    ReLU(),
    Linear(16, 2),
)

optimizer = Adam(model.parameters(), lr=0.001)
criterion = CrossEntropyLoss()

x = Tensor([[-1, -1], [-1, 1], [1, -1], [1, 1]])
targets = [0, 1, 1, 0]

optimizer.zero_grad()

logits = model(x)
loss = criterion(logits, targets)

loss.backward()
optimizer.step()
```

## Training Experiments

| Experiment | Architecture | Training Curves |
|---|---|---|
| XOR | MLP | [View](results/xor_curves.png) |
| MNIST | 784-256-128-10 MLP | [View](results/mnist_curves.png) |
| Fashion-MNIST | Two-layer CNN | [View](results/fashion_mnist_curves.png) |

### Reproduce training

```bash
python examples/train_xor.py
python examples/train_mnist.py --epochs 15 --batch-size 256
python examples/train_fashion_mnist.py --epochs 15 --batch-size 128
```

Datasets are downloaded automatically. Training metrics, curves and
model checkpoints are generated locally.

## Performance Benchmark

CPU benchmark using four threads, five warm-up iterations and fifteen
measured iterations. Results are median batch timings.

| Operation | TensorTorch | PyTorch | Time Ratio |
|---|---:|---:|---:|
| MLP inference | 2.94 ms | 1.67 ms | 1.75x |
| MLP training step | 13.90 ms | 7.92 ms | 1.76x |
| CNN inference | 163.31 ms | 12.06 ms | 13.54x |
| CNN training step | 239.45 ms | 34.47 ms | 6.95x |

![Performance benchmark](results/benchmark_performance.png)

When evaluated using identical trained weights, TensorTorch and PyTorch
produced identical class predictions on all 20,000 test images.
The maximum absolute logit difference was approximately 1.14e-5.

These results are specific to the recorded hardware and configurations.

After training the TensorTorch models, reproduce the comparisons with:

```bash
python -m benchmarks.compare_pytorch --threads 4 --warmup 5 --repeats 15
python -m benchmarks.train_reference --threads 4 --model both
```

## Self-Attention

TensorTorch supports multi-head self-attention with optional causal
masking, implemented using its own tensor operations and autograd engine.

![Causal attention](results/attention_weights.png)

The visualization demonstrates causal masking with initialized weights.
It is not the output of a pretrained language model.

## Testing

```bash
python -m pytest -q
```

The test suite covers tensor operations, gradient accumulation,
broadcasting, finite-difference gradient checks, PyTorch parity,
convolutions, pooling, optimizers, attention and end-to-end training.

## Repository Structure

```text
TensorTorch/
├── tensortorch/       # Core library
│   ├── nn/           # Neural network components
│   └── optim/        # Optimization algorithms
├── tests/            # Correctness and integration tests
├── examples/         # Training scripts and visualizations
├── benchmarks/       # PyTorch reference experiments
├── results/          # Experimental metrics and graphs
├── docs/             # Technical report
└── pyproject.toml
```

## Limitations

TensorTorch is an educational CPU-first framework, not a replacement for
production deep learning libraries. GPU acceleration, distributed
training and advanced kernel optimization are outside its current scope.

## Technical Report

[Read the experimental methodology, results and limitations.](docs/TECHNICAL_REPORT.md)

## Author

Pratham Gupta - IIT Gandhinagar

Developed for Project Avalanche.
