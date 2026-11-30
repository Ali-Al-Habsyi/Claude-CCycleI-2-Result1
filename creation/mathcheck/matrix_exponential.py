"""The documents' "first (and quick) technicality check by solving mathematical
problems": linear ODEs x' = A x, Jordan blocks, the Fibonacci matrix and matrix
exponentials — implemented, verified numerically, and compared with the
statements in the documents (errata are reported, not silently fixed).
"""
from __future__ import annotations

import math
from typing import Dict, List

import numpy as np
from scipy.linalg import expm

PHI = (1.0 + math.sqrt(5.0)) / 2.0


def expm_eig(A: np.ndarray, t: float = 1.0) -> np.ndarray:
    """e^{tA} = C diag(e^{λt}) C^{-1} for diagonalisable A (document item 'One')."""
    lam, C = np.linalg.eig(A)
    return np.real(C @ np.diag(np.exp(lam * t)) @ np.linalg.inv(C))


def ode_modal_solution(A: np.ndarray, x0: np.ndarray, t: float) -> np.ndarray:
    """x(t) = Σ_j v_j exp(λ_j t) c_j with v_j = C e_j and c_j = (C^{-1} x0)_j."""
    lam, C = np.linalg.eig(A)
    c = np.linalg.solve(C, x0)
    return np.real(sum(C[:, j] * np.exp(lam[j] * t) * c[j] for j in range(len(lam))))


def rk4(A: np.ndarray, x0: np.ndarray, t: float, steps: int = 2000) -> np.ndarray:
    h = t / steps
    x = np.array(x0, dtype=np.float64)
    for _ in range(steps):
        k1 = A @ x
        k2 = A @ (x + 0.5 * h * k1)
        k3 = A @ (x + 0.5 * h * k2)
        k4 = A @ (x + h * k3)
        x = x + h * (k1 + 2 * k2 + 2 * k3 + k4) / 6.0
    return x


def jordan_block(lam: float, n: int) -> np.ndarray:
    return lam * np.eye(n) + np.eye(n, k=1)


def jordan_power(lam: float, n: int, k: int) -> np.ndarray:
    """(λI + N)^k = Σ_j C(k, j) λ^{k−j} N^j  (N nilpotent of order n)."""
    out = np.zeros((n, n))
    N = np.eye(n, k=1)
    Nj = np.eye(n)
    for j in range(n):
        if j > k:
            break
        out += math.comb(k, j) * lam ** (k - j) * Nj
        Nj = Nj @ N
    return out


def expm_jordan(lam: float, n: int, t: float = 1.0) -> np.ndarray:
    """e^{t(λI + N)} = e^{λt} Σ_{j<n} t^j N^j / j!."""
    N = np.eye(n, k=1)
    out = np.zeros((n, n))
    Nj = np.eye(n)
    for j in range(n):
        out += t ** j / math.factorial(j) * Nj
        Nj = Nj @ N
    return math.exp(lam * t) * out


def fibonacci(n: int) -> int:
    a, b = 0, 1
    for _ in range(n):
        a, b = b, a + b
    return a


def fibonacci_matrix_power(n: int) -> np.ndarray:
    A = np.array([[1, 1], [1, 0]], dtype=object)
    out = np.array([[1, 0], [0, 1]], dtype=object)
    for _ in range(n):
        out = out.dot(A)
    return out


def run_checks() -> Dict[str, object]:
    rng = np.random.default_rng(0)
    checks: List[Dict[str, object]] = []

    # One: x(t) = e^{tA} x0 for diagonalisable A, modal form vs. expm vs. RK4
    A = rng.normal(size=(4, 4))
    x0 = rng.normal(size=4)
    t = 0.7
    ref = expm(t * A) @ x0
    checks.append({"name": "x(t)=e^{tA}x0, modal form", "max_error": float(np.max(np.abs(ode_modal_solution(A, x0, t) - ref)))})
    checks.append({"name": "x(t)=e^{tA}x0, RK4 integration", "max_error": float(np.max(np.abs(rk4(A, x0, t) - ref)))})
    checks.append({"name": "e^{tA} by eigen-decomposition", "max_error": float(np.max(np.abs(expm_eig(A, t) - expm(t * A))))})

    # Two: y'' − y = 0 written as x' = C x with C = [[0,1],[1,0]]
    C = np.array([[0.0, 1.0], [1.0, 0.0]])
    y0, dy0, tt = 0.3, -1.1, 1.3
    sol = expm(tt * C) @ np.array([y0, dy0])
    closed = np.array([y0 * math.cosh(tt) + dy0 * math.sinh(tt), y0 * math.sinh(tt) + dy0 * math.cosh(tt)])
    checks.append({"name": "y''−y=0: e^{tC} vs cosh/sinh", "max_error": float(np.max(np.abs(sol - closed)))})

    # Three: Jordan powers and exponentials
    lam = 0.9
    for k in (2, 5, 9):
        Jk = np.linalg.matrix_power(jordan_block(lam, 2), k)
        checks.append({"name": f"[[λ,1],[0,λ]]^{k} = [[λ^k, kλ^(k−1)],[0, λ^k]]",
                       "max_error": float(np.max(np.abs(Jk - np.array([[lam ** k, k * lam ** (k - 1)], [0, lam ** k]]))))})
    for n in (2, 4, 6):
        checks.append({"name": f"e^(t(λI+N)) closed form, n={n}",
                       "max_error": float(np.max(np.abs(expm_jordan(lam, n, 0.8) - expm(0.8 * jordan_block(lam, n)))))})
        checks.append({"name": f"(λI+N)^7 binomial form, n={n}",
                       "max_error": float(np.max(np.abs(jordan_power(lam, n, 7) - np.linalg.matrix_power(jordan_block(lam, n), 7))))})

    # Four: the Fibonacci matrix
    for n in (10, 34, 80):
        P = fibonacci_matrix_power(n)
        ok = (P[0, 0] == fibonacci(n + 1)) and (P[0, 1] == fibonacci(n)) and (P[1, 1] == fibonacci(n - 1))
        checks.append({"name": f"[[1,1],[1,0]]^{n} = [[F(n+1),F(n)],[F(n),F(n−1)]] (exact integers)", "max_error": 0.0 if ok else 1.0})
    F_ = np.array([[1.0, 1.0], [1.0, 0.0]])
    lam_f = np.sort(np.linalg.eigvals(F_))[::-1]
    checks.append({"name": "eigenvalues of [[1,1],[1,0]] are φ and −1/φ",
                   "max_error": float(np.max(np.abs(lam_f - np.array([PHI, -1.0 / PHI]))))})
    binet = [(PHI ** n - (-1 / PHI) ** n) / math.sqrt(5) for n in range(30)]
    checks.append({"name": "Binet formula F(n) = (φ^n − (−1/φ)^n)/√5, n<30",
                   "max_error": float(max(abs(binet[n] - fibonacci(n)) for n in range(30)))})
    x_t = expm(0.5 * F_) @ np.array([1.0, 0.0])
    v1, v2 = np.array([PHI, 1.0]), np.array([-1.0 / PHI, 1.0])
    c = np.linalg.solve(np.stack([v1, v2], 1), np.array([1.0, 0.0]))
    modal = c[0] * math.exp(PHI * 0.5) * v1 + c[1] * math.exp(-0.5 / PHI) * v2
    checks.append({"name": "x(t)=c1 e^{φt}[φ,1] + c2 e^{−t/φ}[−1/φ,1] solves x'=Fx, x(0)=[1,0]",
                   "max_error": float(np.max(np.abs(modal - x_t)))})

    errata = [
        {"location": "Final proposal, 'Four'", "claim": "eigenvalues λ1 = φ and λ2 = φ; eigenvectors [+φ, 1], [−φ, 1]",
         "verified": "λ1 = φ ≈ 1.618, λ2 = −1/φ ≈ −0.618; eigenvectors [φ, 1] and [−1/φ, 1] (equivalently [1−φ, 1])"},
        {"location": "Final proposal, 'Four'", "claim": "x(t) = c1 e^{φt}[φ 1] + c2 e^{−φt}[−φ 1]",
         "verified": "the second mode is e^{−t/φ}[−1/φ, 1], not e^{−φt}[−φ, 1]; with x(0) = [1,0] (φ + 1/φ = √5): "
                     "c1 = 1/√5, c2 = −1/√5, i.e. x(t) = (e^{φt}[φ,1] − e^{−t/φ}[−1/φ,1])/√5 (verified numerically)"},
        {"location": "Final proposal, 'Three' / matrix powers",
         "claim": "A^k = [[λ^k, (k−1)λ^(k−1)],[0, λ^k]] (and induction step yielding nλ^n)",
         "verified": "A^k = [[λ^k, k λ^(k−1)],[0, λ^k]]; induction: A^k A = [[λ^(k+1), (k+1)λ^k],[0, λ^(k+1)]]"},
        {"location": "Final proposal, matrix exponential of a Jordan block",
         "claim": "e^{tA} has entries e^λ and (λ−1)/λ · e^λ",
         "verified": "e^{t(λI+N)} = e^{λt}[[1, t],[0, 1]] for the 2×2 block (generally e^{λt} Σ_j t^j N^j / j!)"},
    ]
    return {"checks": checks, "all_passed": all(c["max_error"] < 1e-6 for c in checks), "errata": errata}
