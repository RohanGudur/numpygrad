import numpy as np
from .tensor import Tensor


def ensure_tensor(func):
	def wrapper(x, *args, **kwargs):
		if not isinstance(x, Tensor):
			x = Tensor(x)
		return func(x, *args, **kwargs)
	return wrapper


class Activations:
	@staticmethod
	@ensure_tensor
	def relu(x: Tensor) -> Tensor:
		out = Tensor(np.maximum(0, x.data), _prev=(x,), _op='ReLU')

		def _backward():
			grad_out = out.grad
			x.grad += (x.data > 0) * grad_out

		out._backward = _backward
		return out

	@staticmethod
	@ensure_tensor
	def sigmoid(x: Tensor) -> Tensor:
		out = Tensor(1 / (1 + np.exp(-x.data)), _prev=(x,), _op='Sigmoid')

		def _backward():
			grad_out = out.grad
			x.grad += out.data * (1 - out.data)

		out._backward = _backward
		return out

	@staticmethod
	@ensure_tensor
	def leaky_relu(x: Tensor, alpha: float = 0.01) -> Tensor:
		out = Tensor(np.where(x.data > 0, x.data, x.data * alpha), _prev=(x,), _op='LeakyReLU')

		def _backward():
			grad_out = out.grad
			x.grad += (x.data > 0) * grad_out + (x.data <= 0) * alpha * grad_out
		out._backward = _backward
		return out

	@staticmethod
	@ensure_tensor
	def safe_softmax(x: Tensor) -> Tensor:
		shifted = x.data - np.max(x.data)
		exp_shifted = np.exp(shifted)
		soft = exp_shifted / np.sum(exp_shifted)
		out = Tensor(soft, _prev=(x,), _op='SafeSoftmax')

		def _backward():
			grad_out = out.grad
			x.grad += out.data * (grad_out - np.sum(out.data * grad_out))

		out._backward = _backward
		return out