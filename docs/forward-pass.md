
# Forward Pass: propagación hacia adelante

## 1. ¿Qué es?

El Forward Pass es el proceso mediante el cual
los datos ingresan a una red neuronal y avanzan
a través de sus capas hasta producir una predicción.

## 2. Funcionamiento

El proceso ocurre en cuatro pasos:

1. Se reciben los datos de entrada.
2. Cada neurona calcula una suma ponderada.
3. Se aplica una función de activación.
4. La salida de una capa se utiliza como entrada
   de la siguiente.

## 3. Operación matemática

La neurona calcula:

z = w1*x1 + w2*x2 + ... + wn*xn + b

Después aplica:

y = tanh(z)

Donde:

- x: entradas.
- w: pesos.
- b: bias o sesgo.
- z: suma ponderada.
- y: salida de la neurona.

## 4. Ejemplo

Supongamos:

x1 = 2
x2 = 3

w1 = 0.5
w2 = 0.2
b = 0.1

Entonces:

z = (2 * 0.5) + (3 * 0.2) + 0.1

z = 1.7

La salida será:

y = tanh(1.7)

## 5. Objetivo

El Forward Pass permite obtener una predicción
a partir de los datos ingresados.

Sin embargo, todavía no implica que la red
haya aprendido correctamente.
