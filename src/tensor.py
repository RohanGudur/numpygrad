import numpy as np

class Tensor:
    def __init__(self, data, dtype=np.float64, _prev=(), _op='', requires_grad=True):
      # check instances for scalar or numpy array and assign it as a numpy array
        if isinstance(data, np.ndarray):
            self.data = data.astype(dtype)
        elif isinstance(data, (int, float, np.number)):
            self.data = np.array(data, dtype=dtype)
        elif isinstance(data, (list, tuple)):
            self.data = np.array(data, dtype=dtype)
        else:
            raise TypeError("Unsupported data type for Tensor.")

        self.requires_grad = requires_grad
        self._prev = set(_prev) # all the unique prev contributing nodes are stored in this set
        self._op = _op
        self._ctx = {} # we use this to cache all the detials we need for respective operation in its backward pass
        self.grad = np.zeros_like(self.data) if self.requires_grad else None # gives option for no backprop essentially inferencing
        self._backward = lambda: None

    def __repr__(self):
        return f"Tensor({self.data})"

    @property # if we edit shape on fly it can cause issues so we store it as property
    def shape(self):
        return self.data.shape

    def zero_grad(self): # this well use to set the accumailated gradients to zero before we use it next
        if self.requires_grad:
            self.grad = np.zeros_like(self.data)

    def __add__(self, other):
        other = other if isinstance(other, Tensor) else Tensor(other)
        """
        we add this line on top of every operation as it helps with conditions like
        y=mx + b here bias is a scalar we just convert it to a tensor so it can be traced later
        and bias is scalar so it makes it a tensor
        """
        out = Tensor(self.data + other.data, _prev=(self, other), _op='add')
        """
        we use local caching when the function involves broadcastin so this can later be use for
        unbrodacting isntead of having to claculate whihc aist it was casted over
        """
        out._ctx['lhs_shape'] = self.shape
        out._ctx['rhs_shape'] = other.shape

        def _backward():
            grad_out = out.grad
            self.grad += Tensor._unbroadcast(grad_out, out._ctx['lhs_shape'])
            other.grad += Tensor._unbroadcast(grad_out, out._ctx['rhs_shape'])

        out._backward = _backward
        return out

    def __mul__(self, other):
        other = other if isinstance(other, Tensor) else Tensor(other)
        out = Tensor(self.data * other.data, _prev=(self, other), _op='mul')

        out._ctx['lhs_shape'] = self.shape
        out._ctx['rhs_shape'] = other.shape
        out._ctx['lhs_data'] = self.data
        out._ctx['rhs_data'] = other.data

        def _backward():
            grad_out = out.grad
            self.grad += Tensor._unbroadcast(grad_out * out._ctx['rhs_data'], out._ctx['lhs_shape'])
            other.grad += Tensor._unbroadcast(grad_out * out._ctx['lhs_data'], out._ctx['rhs_shape'])

        out._backward = _backward
        return out

    def __matmul__(self, other):
        other = other if isinstance(other, Tensor) else Tensor(other)
        out = Tensor(self.data @ other.data, _prev=(self, other), _op='matmul')

        def _backward(): # for 2D matrices we dont neede unbroadcating as shapes match
            grad_out = out.grad
            self.grad += grad_out @ other.data.T
            other.grad += grad_out @ self.data.T

        out._backward = _backward
        return out

    def __pow__(self, power):
        assert isinstance(power, (int, float)), "Power must be an integer or float."
        out = Tensor(self.data ** power, _prev=(self,), _op='pow')
        # y = x^n dy/dx is n* x^n-1
        def _backward():
            grad_out = out.grad
            self.grad += grad_out *( power * ( self.data ** (power - 1 )))
        out._backward = _backward
        return out

    def log(self):
        # y = log_e(x)
        # dy/dx = 1/x
        out = Tensor(np.log(self.data), _prev=(self,), _op='log')

        def _backward():
          grad_out = out.grad
          self.grad += (self.data ** -1) * grad_out

        out._backward = _backward
        return out

    def exp(self):
        # y = exp(x)
        # dy/dx = exp(x)
        out = Tensor(np.exp(self.data), _prev=(self,), _op='exp')

        def _backward():
            grad_out = out.grad
            self.grad += out.data * grad_out
        out._backward = _backward
        return out

    def mean(self, axis=None, keepdims=False):
        out = Tensor(np.mean(self.data, axis=axis, keepdims=keepdims), _prev=(self,), _op='Mean')

        def _backward():
            factor = np.prod(self.data.shape) / np.prod(out.data.shape)
            out_grad_expand = np.expand_dims(out.grad, axis=axis if axis else ())
            self.grad += (1 / factor) * out_grad_expand

        out._backward = _backward
        return out

    def sum(self, axis=None, keepdims=False):
        out = Tensor(np.sum(self.data, axis=axis, keepdims=keepdims), _prev=(self,), _op='Sum')

        def _backward():
          out_grad_expand = np.expand_dims(out.grad, axis=axis if axis else ())
          self.grad += out_grad_expand
        out._backward = _backward
        return out

    def abs(self):
        out = Tensor(np.abs(self.data), _prev=(self,), _op='Abs')
        """
         dl/dx
         =1 at x>0
         =-1 at x<0
         =0 at x=0
        """
        def _backward():
          grad_out = out.grad
          self.grad += (self.data>0)*1+(self.data<0)*(-1) * grad_out
        out._backward = _backward
        return out

    def __neg__(self):
        return self * -1

    def __sub__(self, other):
        return self + (-other)

    def __truediv__(self, other):
        other = other if isinstance(other, Tensor) else Tensor(other)
        return self * other**-1

    def backward(self, grad=None):
        if not self.requires_grad:
            return

        if grad is None:
            if self.data.size != 1:
                raise RuntimeError("grad must be specified for non-scalar tensors.")
            grad = np.ones_like(self.data)

        self.grad = grad
        topo = []
        visited = set()

        def build_topo(t):
            if t not in visited:
                visited.add(t)
                for child in t._prev:
                    build_topo(child)
                topo.append(t)

        build_topo(self)

        for node in reversed(topo):
            node._backward()

    @staticmethod
    def _unbroadcast(grad, original_shape):
        while grad.ndim > len(original_shape):
            grad = grad.sum(axis=0)
        for i, (g, o) in enumerate(zip(grad.shape, original_shape)):
            if o == 1 and g != 1:
                grad = grad.sum(axis=i, keepdims=True)
        return grad