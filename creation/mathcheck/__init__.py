"""Mathematical technicality checks of the documents."""
from .matrix_exponential import (
    PHI,
    expm_eig,
    expm_jordan,
    fibonacci,
    fibonacci_matrix_power,
    jordan_block,
    jordan_power,
    ode_modal_solution,
    rk4,
    run_checks,
)

__all__ = ["PHI", "expm_eig", "expm_jordan", "fibonacci", "fibonacci_matrix_power", "jordan_block", "jordan_power",
           "ode_modal_solution", "rk4", "run_checks"]
