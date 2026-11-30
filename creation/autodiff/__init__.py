"""Autodiff engine: reverse mode (Tensor), forward mode (Dual), gradient checks."""
from . import functional
from . import functional as F
from .forward import Dual, directional_derivative
from .gradcheck import GradCheckReport, check_gradients
from .tensor import (
    Tensor,
    as_tensor,
    default_dtype,
    enable_grad,
    get_default_dtype,
    is_grad_enabled,
    no_grad,
    parameters_to_vector,
    set_default_dtype,
    unbroadcast,
    vector_to_parameters,
)

__all__ = [
    "Tensor", "as_tensor", "F", "functional", "Dual", "directional_derivative", "check_gradients",
    "GradCheckReport", "default_dtype", "enable_grad", "get_default_dtype", "is_grad_enabled",
    "no_grad", "parameters_to_vector", "set_default_dtype", "unbroadcast", "vector_to_parameters",
]
