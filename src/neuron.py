
import random
from value import Value


class Neuron:

    def __init__(self, nin):
        self.w = [
            Value(random.uniform(-1, 1))
            for _ in range(nin)
        ]

        self.b = Value(0.0)

    def __call__(self, x):

        activation = sum(
            (wi * xi for wi, xi in zip(self.w, x)),
            self.b
        )

        out = activation.tanh()

        return out

    def parameters(self):
        return self.w + [self.b]
