
from src.value import Value


def test_addition():
    a = Value(2.0)
    b = Value(3.0)

    c = a + b

    assert c.data == 5.0


def test_multiplication():
    a = Value(2.0)
    b = Value(3.0)

    c = a * b

    assert c.data == 6.0


def test_backward_addition():
    a = Value(2.0)
    b = Value(3.0)

    c = a + b
    c.backward()

    assert a.grad == 1.0
    assert b.grad == 1.0


def test_backward_multiplication():
    a = Value(2.0)
    b = Value(3.0)

    c = a * b
    c.backward()

    assert a.grad == 3.0
    assert b.grad == 2.0


def test_tanh():
    a = Value(0.0)

    b = a.tanh()

    assert abs(b.data) < 1e-9
