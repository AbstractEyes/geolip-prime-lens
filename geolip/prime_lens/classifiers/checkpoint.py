"""Safe local checkpoint reload. No pickle, remote code or Hub access."""
from pathlib import Path
import numpy as np
from .core import forward

def load_checkpoint(path,which="final"):
    if which not in ("final","target"):
        raise ValueError("which must be final or target")
    with np.load(Path(path),allow_pickle=False) as archive:
        if which not in archive.files:
            raise ValueError("Requested checkpoint was not produced by this run")
        theta=np.asarray(archive[which],dtype=np.float64)
    if theta.shape!=(460,) or not np.isfinite(theta).all():
        raise ValueError("Expected 460 finite float64 classifier parameters")
    return theta

def predict_raw(path,pixels,which="final"):
    X=np.asarray(pixels,dtype=np.float64)
    if X.ndim!=2 or X.shape[1]!=64 or not np.isfinite(X).all():
        raise ValueError("Expected finite (N,64) raw pixel values")
    logits,_=forward(load_checkpoint(path,which),X/16.)
    return logits.argmax(axis=1)
