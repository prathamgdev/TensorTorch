from ..tensor import Tensor
from .parameter import Parameter


class Module:
    def forward(self, *args, **kwargs) -> Tensor:
        raise NotImplementedError

    def __call__(self, *args, **kwargs) -> Tensor:
        return self.forward(*args, **kwargs)

    def parameters(self) -> list[Parameter]:
        params = []
        visited = set()

        def collect(obj):
            if id(obj) in visited:
                return

            visited.add(id(obj))

            if isinstance(obj, Parameter):
                params.append(obj)

            elif isinstance(obj, Module):
                for value in vars(obj).values():
                    collect(value)

            elif isinstance(obj, (list, tuple)):
                for value in obj:
                    collect(value)

            elif isinstance(obj, dict):
                for value in obj.values():
                    collect(value)

        collect(self)

        return params

    def zero_grad(self):
        for param in self.parameters():
            param.zero_grad()