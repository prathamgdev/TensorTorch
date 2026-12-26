from collections import Counter, defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from tensortorch import Tensor
from tensortorch.graph import trace, node_label, to_dot


x = Tensor(3.0, requires_grad=True)
y = x * x + 2 * x

y.backward()

nodes, edges = trace(y)

depths = {}
groups = defaultdict(list)

for node in nodes:
    depth = (
        1 + max(depths[p] for p in node._prev)
        if node._prev else 0
    )

    depths[node] = depth
    groups[depth].append(node)

positions = {}

for depth, group in groups.items():
    for i, node in enumerate(group):
        positions[node] = (
            depth * 3.0,
            (i - (len(group) - 1) / 2) * 2.0,
        )

fig, ax = plt.subplots(figsize=(11, 5))

for (source, target), count in Counter(edges).items():
    start = positions[source]
    end = positions[target]

    ax.annotate(
        "",
        xy=end,
        xytext=start,
        arrowprops={
            "arrowstyle": "->",
            "color": "#64748b",
            "shrinkA": 35,
            "shrinkB": 35,
            "lw": 1.5,
        },
    )

    if count > 1:
        ax.text(
            (start[0] + end[0]) / 2,
            (start[1] + end[1]) / 2 + 0.2,
            f"x{count}",
        )

for node in nodes:
    px, py = positions[node]

    color = (
        "#dcfce7" if node is y
        else "#dbeafe" if node.requires_grad
        else "#f1f5f9"
    )

    ax.text(
        px, py,
        node_label(node),
        ha="center",
        va="center",
        fontsize=10,
        bbox={
            "boxstyle": "round,pad=0.6",
            "facecolor": color,
            "edgecolor": "#94a3b8",
        },
    )

ax.set_xlim(-1.5, max(depths.values()) * 3 + 1.5)
ax.set_ylim(-2.8, 2.8)
ax.set_title("TensorTorch Computational Graph")
ax.axis("off")

results = Path("results")
results.mkdir(exist_ok=True)

fig.savefig(
    results / "computational_graph.png",
    dpi=200,
    bbox_inches="tight",
)

plt.close(fig)

(results / "computational_graph.dot").write_text(
    to_dot(y),
    encoding="utf-8",
)

print("Output:", y.data)
print("Gradient:", x.grad)
print("Graph nodes:", len(nodes))
