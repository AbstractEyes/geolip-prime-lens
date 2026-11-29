"""Deterministic problems; data generation has no prime-number dependency."""
from dataclasses import dataclass
import hashlib
import numpy as np

@dataclass
class Problem:
    task: str
    A: np.ndarray
    H: np.ndarray
    star: np.ndarray
    x0: np.ndarray
    y: np.ndarray

    def consumer(self, x):
        z = self.A @ x
        if self.task == "nonlinear":
            z = np.tanh(z)
            return z, (1.0 - z*z)[:, None] * self.A
        return z, self.A

    def loss_grad(self, x):
        if self.task == "quadratic":
            d = x - self.star
            return float(0.5*d @ self.H @ d), self.H @ d
        z, J = self.consumer(x)
        r = z - self.y
        return float(0.5*np.mean(r*r)), J.T @ r / len(r)

    def raw_curvature(self, x):
        if self.task == "quadratic":
            return self.H.copy()
        _, J = self.consumer(x)
        return J.T @ J / len(J)

    def error(self, x):
        return float(np.linalg.norm(x-self.star)/max(np.linalg.norm(self.star), 1.0))

    def metadata(self):
        _, J = self.consumer(self.star)
        arrays = (self.A,self.H,self.star,self.x0,self.y)
        return {
            "task": self.task, "parameters": len(self.star),
            "observations": len(self.A),
            "data_sha256": hashlib.sha256(b"".join(a.astype("<f8").tobytes() for a in arrays)).hexdigest(),
            "target_jacobian_singular_values": np.linalg.svd(J,compute_uv=False).tolist(),
            "star": self.star.tolist(), "x0": self.x0.tolist(),
            "A": self.A.tolist(), "H": self.H.tolist(), "y": self.y.tolist(),
        }

def make_problem(task, seed):
    if task not in ("quadratic", "nonlinear"):
        raise ValueError("task must be quadratic or nonlinear")
    rng = np.random.default_rng(seed)
    p = 6
    Q, _ = np.linalg.qr(rng.normal(size=(p,p)))
    star = rng.normal(size=p)
    displacement = rng.normal(size=p)
    displacement *= .5*max(np.linalg.norm(star),1.0)/np.linalg.norm(displacement)
    x0 = star + displacement
    if task == "quadratic":
        H = (Q * np.geomspace(1.0,1e4,p)) @ Q.T
        A = Q.T
        y = A @ star
    else:
        U, _ = np.linalg.qr(rng.normal(size=(32,p)))
        A = (U * np.geomspace(1.0,30.0,p)) @ Q.T
        A /= np.max(np.abs(A @ star))
        y = np.tanh(A @ star)
        H = np.zeros((p,p))
    return Problem(task,A,H,star,x0,y)

def bounded_curvature(raw):
    w, V = np.linalg.eigh((raw+raw.T)*.5)
    damping = 1e-5*max(float(w[-1]),1e-10)
    bounded = np.clip(w+damping,1e-10,1e6)
    return (V * bounded) @ V.T, {
        "damping":damping, "curvature_min":float(bounded[0]),
        "curvature_max":float(bounded[-1]),
        "curvature_clipped":int(np.count_nonzero(bounded != w+damping)),
    }