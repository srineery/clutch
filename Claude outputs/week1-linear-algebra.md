# Week 1 — Linear algebra refresh (16–22 Nov, ~25 h)

**Goal:** be fluent in exactly the linear algebra Clutch uses later:
FD stability (wk 7), local-vol calibration (wk 8), correlated Monte Carlo (wk 9), Kalman filtering (wk 12).

**Exit test:** you can prove, unaided, that the explicit heat scheme is stable iff $r \le \tfrac12$ (Day 6).

---

## Resources
- **Strang, MIT 18.06** (OCW video lectures) — L16, L21, L22, L25, L27, L29
- **Trefethen & Bau, *Numerical Linear Algebra*** — Lectures 3, 4, 5, 11, 12
- **3Blue1Brown, *Essence of Linear Algebra*** — ch. 14 (eigenvectors), for intuition only

---

## Day 1 — Eigenvalues and diagonalisation (4 h)
Strang L21–22.

$$A v = \lambda v,\qquad \det(A-\lambda I)=0$$
$$A = V\Lambda V^{-1}\ \Rightarrow\ A^n = V\Lambda^n V^{-1}$$
$$A^n x \to 0\ \ \forall x \iff \rho(A) := \max_i|\lambda_i| < 1$$

**Why:** every time-stepping scheme is $u^{n+1} = A u^n$. Stability = powers of $A$ stay bounded.

- [ ] Diagonalise $\begin{pmatrix}2&1\\1&2\end{pmatrix}$ by hand; compute $A^{10}$.
- [ ] Show a defective matrix ($\begin{pmatrix}1&1\\0&1\end{pmatrix}$) has $\|A^n\|\to\infty$ despite $\rho(A)=1$.

## Day 2 — Symmetric, positive definite, Cholesky (4 h)
Strang L25, L27.

$$A = A^\top\ \Rightarrow\ A = Q\Lambda Q^\top,\ \ Q^\top Q = I,\ \ \lambda_i\in\mathbb R$$
$$A \succ 0 \iff x^\top A x > 0\ \forall x\neq 0 \iff \lambda_i>0 \iff A = LL^\top$$
$$Z\sim N(0,I),\ \ X = LZ\ \Rightarrow\ \mathrm{Cov}(X) = LL^\top = \Sigma$$

**Why:** covariance matrices (wk 9 correlated team shocks, wk 12 Kalman) are SPD; Cholesky simulates them.

- [ ] Prove eigenvectors of a symmetric matrix for distinct eigenvalues are orthogonal.
- [ ] Cholesky of $\begin{pmatrix}4&2\\2&3\end{pmatrix}$ by hand.

## Day 3 — Norms and SVD (4 h)
Strang L29; Trefethen & Bau L3–5.

$$\|x\|_p = \Big(\sum|x_i|^p\Big)^{1/p},\qquad \|A\| = \max_{x\ne0}\frac{\|Ax\|}{\|x\|}$$
$$\|A\|_1 = \max_j\sum_i|a_{ij}|,\quad \|A\|_\infty = \max_i\sum_j|a_{ij}|,\quad \|A\|_2 = \sigma_{\max} = \sqrt{\lambda_{\max}(A^\top A)}$$
$$A = U\Sigma V^\top,\qquad \rho(A) \le \|A\|\ \text{for any induced norm}$$

- [ ] Prove $\|A\|_2 = \sqrt{\lambda_{\max}(A^\top A)}$.
- [ ] Prove $\rho(A)\le\|A\|$.
- [ ] For symmetric $A$: show $\|A\|_2 = \rho(A)$.

## Day 4 — Conditioning and least squares (4 h)
Trefethen & Bau L11–12; Strang L16.

$$\kappa(A) = \|A\|\,\|A^{-1}\| \;\overset{2\text{-norm}}{=}\; \frac{\sigma_{\max}}{\sigma_{\min}}$$
$$Ax=b,\ A(x+\delta x)=b+\delta b\ \Rightarrow\ \frac{\|\delta x\|}{\|x\|}\le\kappa(A)\frac{\|\delta b\|}{\|b\|}$$
$$\min_\beta\|y-X\beta\|_2:\quad X^\top X\hat\beta = X^\top y,\qquad \kappa(X^\top X)=\kappa(X)^2$$

**Why:** calibration fits (wk 3–8) are least squares; normal equations square the condition number → use QR / `lstsq`.

- [ ] Derive the $\kappa$ error bound.
- [ ] Show $\kappa(X^\top X) = \kappa(X)^2$ via the SVD.

## Day 5 — Tridiagonal systems (4 h)
$$T = \mathrm{tridiag}(a, b, a)\in\mathbb R^{n\times n}:\qquad \lambda_k = b + 2a\cos\frac{k\pi}{n+1},\quad v_k^{(j)} = \sin\frac{jk\pi}{n+1}$$

**Thomas algorithm** for $\mathrm{tridiag}(l_i, d_i, u_i)\,x = f$, $O(n)$:
$$c'_1=\frac{u_1}{d_1},\ f'_1=\frac{f_1}{d_1};\quad c'_i=\frac{u_i}{d_i-l_ic'_{i-1}},\ f'_i=\frac{f_i-l_if'_{i-1}}{d_i-l_ic'_{i-1}};\quad x_n=f'_n,\ x_i=f'_i-c'_ix_{i+1}$$
Stable without pivoting if diagonally dominant: $|d_i|\ge|l_i|+|u_i|$.

- [ ] Verify $v_k$ is an eigenvector (use $\sin(\theta+\phi)+\sin(\theta-\phi)=2\sin\theta\cos\phi$).
- [ ] Code: `thomas`, `tridiag_eigs` (exercise code at the end).

## Day 6 — Capstone: stability of the explicit heat scheme (5 h)
$u_t = \tfrac12\sigma^2 u_{xx}$, grid $\Delta x,\Delta t$, $r = \dfrac{\sigma^2\Delta t}{2\Delta x^2}$:
$$u^{n+1} = A u^n,\qquad A = I + r\,\mathrm{tridiag}(1,-2,1)$$
$$\lambda_k(A) = 1 - 4r\sin^2\frac{k\pi}{2(n+1)}\ \Rightarrow\ \rho(A)\le1 \iff r\le\tfrac12$$

- [ ] Derive $\lambda_k(A)$ from Day 5.
- [ ] Code: run the scheme at $r=0.49$ and $r=0.51$; watch the second blow up.
- [ ] Implicit scheme $(I - rT)u^{n+1}=u^n$: show $\lambda_k = 1/(1+4r\sin^2\cdot)\in(0,1)$ for all $r>0$ (unconditionally stable) — solve each step with `thomas`.

This is the exact scheme in `src/clutch/numerics/fd.py` (wk 7), with $X_t$ in place of heat.

---

## Self-check (end of week, closed book)
1. When does $A^n x\to0$ for all $x$? Why isn't $\rho(A)\le1$ enough for non-normal $A$?
2. State the spectral theorem. Why are covariance matrices SPD?
3. Define $\kappa(A)$. Why avoid the normal equations?
4. Eigenvalues of $\mathrm{tridiag}(1,-2,1)$?
5. Stability condition for explicit FD on $u_t=\tfrac12\sigma^2u_{xx}$, with proof.

---

## Exercise code
Save as `week1_linalg.py`, fill in the TODOs, run `python week1_linalg.py`. `thomas` moves into `src/clutch/numerics/fd.py` in week 7.

```python
"""Week 1 linear algebra exercises. Run: python week1_linalg.py

Fill in each TODO; the checks at the bottom must all pass.
`thomas` moves into src/clutch/numerics/fd.py in week 7.
"""
import numpy as np


def thomas(lower, diag, upper, f):
    """Solve a tridiagonal system in O(n).

    lower: sub-diagonal (length n-1), diag: (n), upper: super-diagonal (n-1), f: (n).
    """
    raise NotImplementedError  # TODO Day 5


def tridiag_eigs(a, b, n):
    """Closed-form eigenvalues of tridiag(a, b, a) of size n, sorted ascending."""
    raise NotImplementedError  # TODO Day 5


def explicit_heat(r, n=50, steps=2000):
    """Explicit scheme u^{n+1} = (I + r*tridiag(1,-2,1)) u^n, zero boundaries.

    Start from a rough initial condition (e.g. random) and return max|u| after `steps`.
    """
    raise NotImplementedError  # TODO Day 6


def implicit_heat(r, n=50, steps=2000):
    """Implicit scheme (I - r*tridiag(1,-2,1)) u^{n+1} = u^n, each step via `thomas`."""
    raise NotImplementedError  # TODO Day 6


def correlated_normals(cov, size, rng):
    """Draw `size` samples from N(0, cov) via Cholesky."""
    raise NotImplementedError  # TODO Day 2


def condition_growth(ns=(10, 20, 40, 80, 160)):
    """Return kappa_2 of tridiag(1,-2,1) for each n. Expect growth ~ n^2 — explain why."""
    raise NotImplementedError  # TODO Day 4


if __name__ == "__main__":
    rng = np.random.default_rng(0)

    n = 200
    lo, up = rng.uniform(-1, 1, n - 1), rng.uniform(-1, 1, n - 1)
    d = 3 + rng.uniform(0, 1, n)  # diagonally dominant
    f = rng.normal(size=n)
    A = np.diag(d) + np.diag(lo, -1) + np.diag(up, 1)
    assert np.allclose(thomas(lo, d, up, f), np.linalg.solve(A, f)), "thomas"

    T = np.diag(-2 * np.ones(30)) + np.diag(np.ones(29), 1) + np.diag(np.ones(29), -1)
    assert np.allclose(tridiag_eigs(1, -2, 30), np.sort(np.linalg.eigvalsh(T))), "eigs"

    assert explicit_heat(0.49) < 1e3, "explicit r=0.49 should be stable"
    assert explicit_heat(0.51) > 1e3, "explicit r=0.51 should blow up"
    assert implicit_heat(5.0) < 1e3, "implicit should be stable for any r"

    cov = np.array([[1.0, 0.6], [0.6, 2.0]])
    X = correlated_normals(cov, 200_000, rng)
    assert np.allclose(np.cov(X.T), cov, atol=0.02), "cholesky"

    k = condition_growth()
    print("kappa by n:", np.round(k, 1))
    print("All checks passed.")
```
