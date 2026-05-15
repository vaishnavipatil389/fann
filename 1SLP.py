# Simple Single Layer Perceptron with Graph

import numpy as np
import matplotlib.pyplot as plt

# Input data
X = np.array([[0,0],
              [0,1],
              [1,0],
              [1,1]])

# Target output
y = np.array([0, 0, 0, 1])

# Initialize weights and bias
w = np.zeros(2)
b = 0
lr = 0.1

# Training
for epoch in range(5):
    for i in range(len(X)):

        net = np.dot(X[i], w) + b
        output = 1 if net >= 0 else 0

        error = y[i] - output

        w = w + lr * error * X[i]
        b = b + lr * error

# Plot graph
for i in range(len(X)):
    if y[i] == 0:
        plt.scatter(X[i][0], X[i][1], color='red')
    else:
        plt.scatter(X[i][0], X[i][1], color='green')

plt.xlabel("X1")
plt.ylabel("X2")
plt.title("Single Layer Perceptron")
plt.show()

# This graph shows:

# Red points → Output 0
# Green point → Output 1