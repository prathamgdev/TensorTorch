from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from tensortorch import Tensor, no_grad
from tensortorch.nn import MultiHeadSelfAttention


rng = np.random.default_rng(42)

model = MultiHeadSelfAttention(
    embed_dim=8,
    num_heads=2,
    causal=True,
    rng=rng,
)

x = Tensor(rng.normal(size=(1, 6, 8)))

with no_grad():
    output = model(x)
    weights = model.attention_weights(x).data[0]

fig, axes = plt.subplots(1, 2, figsize=(9, 4))

for head, ax in enumerate(axes):
    image = ax.imshow(
        weights[head],
        cmap="Blues",
        vmin=0,
        vmax=1,
    )

    ax.set_title(f"Attention Head {head + 1}")
    ax.set_xlabel("Key token")
    ax.set_ylabel("Query token")

fig.colorbar(image, ax=axes, label="Attention probability")

fig.suptitle("TensorTorch Causal Self-Attention")

Path("results").mkdir(exist_ok=True)

fig.savefig(
    "results/attention_weights.png",
    dpi=200,
    bbox_inches="tight",
)

plt.close(fig)

print("Input shape:", x.shape)
print("Output shape:", output.shape)
print("Attention weights shape:", weights.shape)
