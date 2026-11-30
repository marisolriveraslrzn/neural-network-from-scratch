
from src.mlp import MLP
from src.value import Value


def test_mlp_output():
    model = MLP(3, [4, 4, 1])

    inputs = [
        Value(1.0),
        Value(2.0),
        Value(3.0)
    ]

    output = model(inputs)

    assert len(output) == 1
    assert isinstance(output[0], Value)


def test_mlp_parameters():
    model = MLP(3, [4, 4, 1])

    parameters = model.parameters()

    assert len(parameters) == 41


def test_mlp_backward():
    model = MLP(2, [4, 1])

    inputs = [
        Value(1.0),
        Value(0.0)
    ]

    output = model(inputs)[0]

    loss = output ** 2

    loss.backward()

    assert any(
        p.grad != 0
        for p in model.parameters()
    )
