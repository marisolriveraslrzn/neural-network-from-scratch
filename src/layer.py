
from neuron import Neuron


class Layer:

    def __init__(self, nin, nout):
        self.neurons = [
            Neuron(nin)
            for _ in range(nout)
        ]

    def __call__(self, x):
        outputs = [
            neuron(x)
            for neuron in self.neurons
        ]

        return outputs

    def parameters(self):
        return [
            parameter
            for neuron in self.neurons
            for parameter in neuron.parameters()
        ]
