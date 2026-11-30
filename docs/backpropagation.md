
# Backpropagation: propagación hacia atrás

## 1. ¿Qué es?

Backpropagation es el algoritmo que permite calcular
cómo contribuye cada parámetro de una red neuronal
al error de sus predicciones.

Utiliza la regla de la cadena para calcular
los gradientes de los pesos y los bias.

## 2. Función de pérdida

Para este proyecto utilizamos Mean Squared Error (MSE).

L = (1/n) * sum((prediccion - valor_real)^2)

La función de pérdida mide la diferencia
entre las predicciones y los resultados esperados.

## 3. Proceso

1. La red genera una predicción.
2. Se calcula el error.
3. Se ejecuta backward().
4. Los gradientes se propagan por el grafo computacional.
5. Se actualizan los pesos y los bias.

## 4. Gradient Descent

Los parámetros se actualizan mediante:

parametro_nuevo =
parametro_anterior - learning_rate * gradiente

El learning rate determina el tamaño del paso
que se utiliza para actualizar los parámetros.

## 5. Objetivo

Repetir el proceso de entrenamiento para reducir
la función de pérdida y mejorar las predicciones.

## 6. Relación con Value

La clase Value almacena los gradientes y registra
las operaciones necesarias para realizar
la diferenciación automática.

El método backward() recorre el grafo computacional
en orden inverso y propaga los gradientes.
