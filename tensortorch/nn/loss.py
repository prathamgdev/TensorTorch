from ..tensor import Tensor
from .functional import cross_entropy
from .module import Module


class CrossEntropyLoss(Module):
    def forward(self, logits: Tensor, targets) -> Tensor:
        return cross_entropy(logits, targets)
