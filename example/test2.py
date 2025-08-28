from src import Tensor, Losses, Activations
import numpy as np

# Input tensor
x = Tensor(np.array([1.0, -2.0, 3.0]))

# Apply activation
y = Activations.relu(x)

# Define target and compute loss
target = Tensor(np.array([0.0, 0.0, 0.0]))
loss = Losses.mse(y, target)

# Backpropagate
loss.backward()

print("y:", y.data)
print("loss:", loss.data)
print("x.grad:", x.grad) 