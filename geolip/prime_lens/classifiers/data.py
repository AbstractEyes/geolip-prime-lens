"""Public packaged digits with explicit train/dev/test and training-only probes."""
from dataclasses import dataclass
import hashlib
import json
import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

@dataclass
class Data:
    X: np.ndarray
    y: np.ndarray
    train: np.ndarray
    dev: np.ndarray
    test: np.ndarray
    probes: np.ndarray
    metadata: dict

def make_data():
    raw=load_digits()
    X=np.asarray(raw.data,dtype=np.float64)/16.0
    y=np.asarray(raw.target,dtype=np.int64)
    indices=np.arange(len(y))
    train,other=train_test_split(indices,test_size=.4,stratify=y,random_state=314159)
    dev,test=train_test_split(other,test_size=.5,stratify=y[other],random_state=314160)
    probes,_=train_test_split(train,train_size=32,stratify=y[train],random_state=24680)
    assert (len(train),len(dev),len(test),len(probes))==(1078,359,360,32)
    assert not set(train)&set(test) and not set(train)&set(dev) and not set(test)&set(dev)
    meta={"dataset":"sklearn.datasets.load_digits","examples":len(y),"features":64,"classes":10,
          "dataset_sha256":hashlib.sha256(X.astype("<f8").tobytes()+y.astype("<i8").tobytes()).hexdigest(),
          "train_indices":train.tolist(),"dev_indices":dev.tolist(),"test_indices":test.tolist(),
          "probe_indices":probes.tolist(),"anchor_identities":[[int(i),c] for i in probes for c in range(10)],
          "class_counts":{name:np.bincount(y[index],minlength=10).tolist() for name,index in
                          (("train",train),("dev",dev),("test",test),("probes",probes))}}
    meta["split_sha256"]=hashlib.sha256(json.dumps(meta,sort_keys=True,separators=(",",":")).encode()).hexdigest()
    return Data(X,y,train,dev,test,probes,meta)

def batches(data,seed,steps):
    rng=np.random.default_rng(seed+210000)
    result=[]
    while len(result)<steps:
        order=rng.permutation(data.train)
        result.extend(order[i:i+64] for i in range(0,len(order),64))
    return result[:steps]
