# Mushrooms-Classification

# Clasificación de Hongos Venenosos — Regresión Logística desde cero

Modelo de clasificación binaria que predice si un hongo es **venenoso o comestible** a partir de sus características físicas, implementado **manualmente con NumPy** (sin usar `sklearn` para el entrenamiento).

## Descripción del problema

A partir del dataset [Mushroom Dataset (UCI)](https://archive.ics.uci.edu/dataset/73/mushroom), el modelo aprende a clasificar hongos según atributos como color del sombrero, forma, textura, olor, hábitat y otros. La variable objetivo es binaria: `p` (venenoso) o `e` (comestible).

## ¿Qué hace el modelo?

1. **Preprocesamiento**: One-Hot Encoding para convertir variables categóricas en numéricas
2. **División del dataset**: 70% entrenamiento / 30% prueba
3. **Entrenamiento manual**: implementación de la función sigmoid, binary cross-entropy y descenso de gradiente sin librerías de ML
4. **Evaluación**: accuracy, matriz de confusión, classification report y curva de pérdida

## Implementación desde cero

```python
# Función sigmoid
def sigmoid(z):
    return 1 / (1 + np.exp(-z))

# Función de pérdida (Binary Cross-Entropy)
def compute_loss(y, y_pred):
    m = y.shape[0]
    return -1/m * np.sum(y * np.log(y_pred + 1e-15) + (1 - y) * np.log(1 - y_pred + 1e-15))

# Entrenamiento con descenso de gradiente
def train(X, y, learning_rate, iterations):
    W = np.zeros((X.shape[1], 1))
    b = 0
    for i in range(iterations):
        A = sigmoid(np.dot(X, W) + b)
        dw = (1/m) * np.dot(X.T, (A - y))
        db = (1/m) * np.sum(A - y)
        W -= learning_rate * dw
        b -= learning_rate * db
    return W, b
```

## Resultados

| Métrica | Valor |
|--------|-------|
| Accuracy | ~99% |
| Iteraciones | 1000 |
| Learning rate | 0.1 |

## Tecnologías

- Python 3
- NumPy
- Pandas
- Matplotlib / Seaborn
- Scikit-learn (solo para métricas de evaluación)

## ¿Por qué es interesante?

La mayoría de implementaciones usan `sklearn.linear_model.LogisticRegression()` directamente. Este modelo implementa el algoritmo completo desde los gradientes, lo que permite entender exactamente qué aprende el modelo en cada iteración.
