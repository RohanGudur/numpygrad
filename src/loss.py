import numpy as np
from .tensor import Tensor


class Losses:
	@staticmethod
	def mse(x: Tensor, y: Tensor) -> Tensor:
		return ((x - y) ** 2).mean()