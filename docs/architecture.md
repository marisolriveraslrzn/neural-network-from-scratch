
# Arquitectura de la red neuronal

## 1. Introducción

Este proyecto implementa una red neuronal multicapa
(Multi-Layer Perceptron) desde cero utilizando Python.

El objetivo es comprender cómo funcionan internamente
los componentes fundamentales de una red neuronal.

## 2. Componentes principales

La arquitectura está formada por cuatro clases:

### Value

Representa un valor numérico y almacena su gradiente.

También registra las operaciones matemáticas que
permiten construir el grafo computacional.

### Neuron

Representa una neurona artificial.

Recibe entradas, aplica pesos y bias, y utiliza
una función de activación para producir una salida.

### Layer

Agrupa varias neuronas que reciben las mismas entradas.

Cada neurona produce una salida independiente.

### MLP

Conecta varias capas para construir una red neuronal.

La salida de una capa se convierte en la entrada
de la siguiente.

## 3. Arquitectura utilizada

Modelo:

MLP(3, [4, 4, 1])

Esto representa:

- 3 entradas.
- Primera capa: 4 neuronas.
- Segunda capa: 4 neuronas.
- Capa de salida: 1 neurona.

## 4. Flujo de información

Value → Neuron → Layer → MLP

Los datos avanzan desde las entradas hasta la salida
final de la red.

## 5. Tecnologías

- Python
- Programación orientada a objetos
- Diferenciación automática
- Backpropagation
- Gradient Descent
