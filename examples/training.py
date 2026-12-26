from contextlib import nullcontext

import numpy as np

from tensortorch import Tensor, no_grad


def run_epoch(
    model,
    criterion,
    x,
    y,
    batch_size,
    optimizer=None,
    rng=None,
    augment=False,
    log_every=0,
):
    indices = (
        rng.permutation(len(y))
        if rng is not None
        else np.arange(len(y))
    )

    total_loss = 0.0
    total_correct = 0

    num_batches = (len(y) + batch_size - 1) // batch_size
    context = no_grad() if optimizer is None else nullcontext()

    with context:
        for step, start in enumerate(
            range(0, len(y), batch_size), start=1
        ):
            batch = indices[start:start + batch_size]

            images = x[batch]
            targets = y[batch]

            if augment and optimizer is not None:
                if rng is None:
                    raise ValueError("Augmentation requires an RNG")

                mask = rng.random(len(batch)) < 0.5
                images[mask] = images[mask, :, :, ::-1]

            inputs = Tensor(images)

            if optimizer is not None:
                optimizer.zero_grad()

            logits = model(inputs)
            loss = criterion(logits, targets)

            if optimizer is not None:
                loss.backward()
                optimizer.step()

            predictions = np.argmax(logits.data, axis=1)

            total_loss += loss.data.item() * len(batch)
            total_correct += int(np.sum(predictions == targets))

            if log_every and step % log_every == 0:
                processed = min(
                    start + batch_size, len(y)
                )

                print(
                    f"  Batch {step}/{num_batches} | "
                    f"Loss: {total_loss / processed:.4f} | "
                    f"Accuracy: {total_correct / processed:.2%}",
                    flush=True,
                )

    return total_loss / len(y), total_correct / len(y)
