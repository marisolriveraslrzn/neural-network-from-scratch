
from src.neuron import Neuron
from src.value import Value


def test_neuron_output():
    neuron = Neuron(3)

    inputs = [
        Value(1.0),
        Value(2.0),
        Value(3.0)
    ]

    output = neuron(inputs)

    assert isinstance(output, Value)


def test_neuron_parameters():
    neuron = Neuron(3)

    parameters = neuron.parameters()

    # 3 pesos + 1 bias
    assert len(parameters) == 4


def test_neuron_output_range():
    neuron = Neuron(2)

    inputs = [
        Value(1.0),
        Value(2.0)
    ]

    output = neuron(inputs)

    assert -1 <= output.data <= 1
