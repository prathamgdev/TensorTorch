import argparse
import json
import os
import platform
import time
from pathlib import Path
from statistics import median

import numpy as np
import torch
import torch.nn as nn

from threadpoolctl import threadpool_info, threadpool_limits

from tensortorch import Tensor, no_grad
from tensortorch.nn import (
    Linear, ReLU, Sequential,
    Conv2D, MaxPool2D, Flatten,
    CrossEntropyLoss,
)
from tensortorch.optim import Adam

from examples.data_utils import load_dataset


def build_models(name):
    if name == "mnist":
        model = Sequential(
            Linear(784, 256),
            ReLU(),
            Linear(256, 128),
            ReLU(),
            Linear(128, 10),
        )

        reference = nn.Sequential(
            nn.Linear(784, 256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, 10),
        )
    else:
        model = Sequential(
            Conv2D(1, 16, 3, padding=1),
            ReLU(),
            MaxPool2D(2),
            Conv2D(16, 32, 3, padding=1),
            ReLU(),
            MaxPool2D(2),
            Flatten(),
            Linear(1568, 128),
            ReLU(),
            Linear(128, 10),
        )

        reference = nn.Sequential(
            nn.Conv2d(1, 16, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Flatten(),
            nn.Linear(1568, 128),
            nn.ReLU(),
            nn.Linear(128, 10),
        )

    with np.load(f"checkpoints/{name}_best.npz") as saved:
        params = model.parameters()

        if len(saved.files) != len(params):
            raise ValueError("Checkpoint parameter count mismatch")

        for i, param in enumerate(params):
            value = saved[f"arr_{i}"]

            if value.shape != param.shape:
                raise ValueError("Checkpoint parameter shape mismatch")

            param.data[...] = value

    with torch.no_grad():
        for param, ref in zip(
            model.parameters(),
            reference.parameters(),
            strict=True,
        ):
            ref.copy_(torch.from_numpy(param.data))

    return model, reference


def compare_accuracy(model, reference, x, y, batch_size):
    correct_tt = 0
    correct_pt = 0
    agreement = 0
    max_error = 0.0

    reference.eval()

    with no_grad(), torch.no_grad():
        for start in range(0, len(y), batch_size):
            xb = x[start:start + batch_size]
            targets = y[start:start + batch_size]

            a = model(Tensor(xb)).data
            b = reference(torch.from_numpy(xb)).numpy()

            pred_a = a.argmax(axis=1)
            pred_b = b.argmax(axis=1)

            correct_tt += int(np.sum(pred_a == targets))
            correct_pt += int(np.sum(pred_b == targets))
            agreement += int(np.sum(pred_a == pred_b))

            max_error = max(
                max_error,
                float(np.max(np.abs(a - b))),
            )

    return {
        "tensortorch_accuracy": correct_tt / len(y),
        "pytorch_accuracy": correct_pt / len(y),
        "prediction_agreement": agreement / len(y),
        "max_absolute_logit_error": max_error,
        "test_samples": len(y),
    }


def inference(model, x, grad_context):
    start = time.perf_counter()

    with grad_context():
        model(x)

    return {
        "inference_ms": (time.perf_counter() - start) * 1000
    }


def training_step(model, x, y, criterion, optimizer, clear):
    clear()

    t0 = time.perf_counter()

    loss = criterion(model(x), y)

    t1 = time.perf_counter()

    loss.backward()

    t2 = time.perf_counter()

    optimizer.step()

    t3 = time.perf_counter()

    return {
        "forward_loss_ms": (t1 - t0) * 1000,
        "backward_ms": (t2 - t1) * 1000,
        "optimizer_ms": (t3 - t2) * 1000,
        "training_step_ms": (t3 - t0) * 1000,
    }


def measure_pair(tt_fn, pt_fn, warmup, repeats):
    samples = {
        "tensortorch": [],
        "pytorch": [],
    }

    functions = [
        ("tensortorch", tt_fn),
        ("pytorch", pt_fn),
    ]

    for i in range(warmup + repeats):
        order = functions if i % 2 == 0 else functions[::-1]

        for name, fn in order:
            result = fn()

            if i >= warmup:
                samples[name].append(result)

    return {
        name: {
            key: median(item[key] for item in values)
            for key in values[0]
        }
        for name, values in samples.items()
    }


def benchmark(name, warmup, repeats):
    print(f"\nBenchmarking {name}...", flush=True)

    summary = json.loads(
        Path(f"results/{name}_summary.json").read_text()
    )

    batch_size = summary["batch_size"]
    seed = summary["seed"]

    train, _, test = load_dataset(name, seed=seed)

    x_train, y_train = train
    x_test, y_test = test

    if name == "mnist":
        x_train = x_train.reshape(-1, 784)
        x_test = x_test.reshape(-1, 784)

    model, reference = build_models(name)

    accuracy = compare_accuracy(
        model, reference, x_test, y_test, batch_size
    )

    xb = x_train[:batch_size]
    yb = y_train[:batch_size]

    x_tt = Tensor(xb)
    x_pt = torch.from_numpy(xb)
    y_pt = torch.from_numpy(yb)

    inference_times = measure_pair(
        lambda: inference(model, x_tt, no_grad),
        lambda: inference(reference, x_pt, torch.no_grad),
        warmup,
        repeats,
    )

    reference.train()

    optimizer_tt = Adam(
        model.parameters(), lr=summary["learning_rate"]
    )

    optimizer_pt = torch.optim.Adam(
        reference.parameters(), lr=summary["learning_rate"]
    )

    criterion_tt = CrossEntropyLoss()

    training_times = measure_pair(
        lambda: training_step(
            model, x_tt, yb,
            criterion_tt, optimizer_tt,
            optimizer_tt.zero_grad,
        ),
        lambda: training_step(
            reference, x_pt, y_pt,
            nn.functional.cross_entropy, optimizer_pt,
            lambda: optimizer_pt.zero_grad(set_to_none=True),
        ),
        warmup,
        repeats,
    )

    timings = {
        backend: {
            **inference_times[backend],
            **training_times[backend],
        }
        for backend in ["tensortorch", "pytorch"]
    }

    ratios = {
        key: timings["tensortorch"][key] / timings["pytorch"][key]
        for key in timings["tensortorch"]
    }

    result = {
        "dataset": name,
        "batch_size": batch_size,
        "accuracy_comparison": accuracy,
        "median_times_ms": timings,
        "tensortorch_over_pytorch_ratio": ratios,
    }

    print(json.dumps(result, indent=2), flush=True)

    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--repeats", type=int, default=15)

    args = parser.parse_args()

    if min(args.threads, args.repeats) <= 0 or args.warmup < 0:
        parser.error("Invalid benchmark settings")

    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)

    with threadpool_limits(
        limits=args.threads,
        user_api="blas",
    ):
        report = {
            "environment": {
                "platform": platform.platform(),
                "processor": platform.processor(),
                "logical_cpus": os.cpu_count(),
                "python": platform.python_version(),
                "numpy": np.__version__,
                "pytorch": torch.__version__,
                "threads": args.threads,
                "warmup": args.warmup,
                "repeats": args.repeats,
                "threadpools": [
                    {
                        key: pool.get(key)
                        for key in (
                            "internal_api", "num_threads", "version"
                        )
                    }
                    for pool in threadpool_info()
                ],
            },
            "benchmarks": [],
        }

        for name in ["mnist", "fashion_mnist"]:
            result = benchmark(
                name, args.warmup, args.repeats
            )

            report["benchmarks"].append(result)

            Path("results/pytorch_benchmark.json").write_text(
                json.dumps(report, indent=2),
                encoding="utf-8",
            )


if __name__ == "__main__":
    main()
