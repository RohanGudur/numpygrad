from src import Tensor, Losses
import numpy as np

# Define tensors
a = Tensor(np.array([1, 2, 3]))
b = Tensor(np.array([4, 5, 6]))

# Forward pass
c = a * b   # elementwise multiplication

# Backward pass
c.backward(np.ones_like(c.data))

print("a.grad:", a.grad)  # -> [4, 5, 6]
print("b.grad:", b.grad)  # -> [1, 2, 3]
