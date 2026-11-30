
from mlp import MLP
from value import Value

# Dataset XOR
X = [
    [0.0, 0.0],
    [0.0, 1.0],
    [1.0, 0.0],
    [1.0, 1.0]
]

# Etiquetas transformadas para tanh
Y = [-1.0, 1.0, 1.0, -1.0]

# Crear red neuronal
model = MLP(2, [4, 1])

learning_rate = 0.05
epochs = 1000

for epoch in range(epochs):

    # Forward pass
    predictions = [
        model(x)[0]
        for x in X
    ]

    # Mean Squared Error
    loss = sum(
        (pred - target) ** 2
        for pred, target in zip(predictions, Y)
    ) / len(Y)

    # Reiniciar gradientes
    for p in model.parameters():
        p.grad = 0.0

    # Backward pass
    loss.backward()

    # Gradient descent
    for p in model.parameters():
        p.data -= learning_rate * p.grad

    if epoch % 100 == 0:
        print(
            f"Epoch {epoch}: "
            f"Loss = {loss.data:.6f}"
        )

# Evaluación
print("\nPredicciones finales:")

for x in X:
    prediction = model(x)[0]
    print(
        f"{x} -> {prediction.data:.4f}"
    )
