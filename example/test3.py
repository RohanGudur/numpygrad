from src import Tensor, Losses, Activations

# From Python list
x = Tensor([1.0, -2.0, 3.0])
# From Python scalar
s = Tensor(2.0)

# Use in ops
y = Activations.relu(x)
loss = Losses.mse(y, s)
loss.backward()

print("x:", x.data)
print("s:", s.data)
print("loss:", loss.data)
print("x.grad:", x.grad) 