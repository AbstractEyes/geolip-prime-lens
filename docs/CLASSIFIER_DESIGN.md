# Classifier design: a small, fully trained network

This stage tests the six optimizer arms on the same 460 trainable parameters.
It is an accuracy and optimization experiment. It does not establish a physical
interpretation of primes or a general neural-network advantage.

## Data and model

The data are the 1,797 examples packaged with
[scikit-learn's load_digits](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_digits.html):
ten digit classes, 8-by-8 images, and 64 input features. The package contains
the test portion of the original UCI optical-recognition dataset. This experiment
makes its own stratified nominal 60/20/20 train/validation/test split within those
1,797 examples. It is neither MNIST nor a reproduction of the original UCI
benchmark split; accuracy numbers from those settings are not matched baselines.

The model is:

```text
x: 64 features
h = tanh(U [x; 1])       U: 6 x 65, including hidden biases
logits = V [h; 1]        V: 10 x 7, including output biases
loss = softmax cross-entropy
parameters = 390 + 70 = 460
```

Both layers are trained from initialization. No frozen feature extractor or
pretrained representation supplies the classifier. The dated protocol fixes
preprocessing, split indices, initialization seeds, tuning budget, and evaluation
rules before results are interpreted.

## What Lens means here

Flatten the parameters in declared order. Partition the hidden-layer parameters
into three blocks of 130 and the output layer into one block of 70. On 32 fixed
training probes, the generalized Gauss-Newton block is

```text
G_b = (1/32) sum_n J_nb^T [diag(p_n) - p_n p_n^T] J_nb
```

Here p_n is the model's softmax probability vector and J_nb is the logit Jacobian
with respect to parameter block b. Each within-block matrix is computed exactly
for those probes. Cross-block interactions are discarded; this is not the full
460-by-460 curvature matrix or the exact loss Hessian. Blocks are damped and
bounded according to the protocol and refreshed every five updates.

For softmax cross-entropy, this GGN is also the Fisher obtained by averaging over
labels drawn from the current model on the fixed inputs. It is not the empirical
Fisher formed from outer products using the observed labels.

With alpha zero, Lens is exactly the ordinary damped block-GGN update in this
implementation. The name does not designate a new distinct curvature optimizer.
[K-FAC](https://arxiv.org/abs/1503.05671) is relevant precedent for structured
Fisher approximations; this small exact-block construction is not K-FAC's
Kronecker factorization.

## Separate structural modulation

For the prime variants, centered logits, crowding descriptors, and their
parameter Jacobians are recomputed each update. Centering removes the common
logit-shift degree of freedom. The declared normalized pullback maps these
consumer coordinates into each parameter block; directions are never inserted
across incompatible dimensions.

Within each block, continuous signed weighted outer products are trace-centered
and Frobenius-normalized to form S_b. With alpha fixed at 0.2,

```text
M_b = B_b^(1/2) exp(alpha S_b) B_b^(1/2)
delta_theta_b = -learning_rate * M_b^(-1) gradient_b
```

The prime-log phase clock and the structural directions are distinct ingredients.
Prime IDs are assigned independently of the task data; their assignment is
arbitrary, not an intrinsic physical correspondence. Alpha zero removes
modulation exactly. Frobenius matching bounds the spectral norm but does not
make all modulation eigenvalue spectra identical.

| Arm | Question it answers |
| --- | --- |
| Pure Adam, weight decay zero | How does a matched, tuned standard adaptive baseline perform? |
| Lens | What does the damped block-GGN curvature baseline provide? |
| PrimeLens | Does prime-phase structural modulation improve on that baseline? |
| Matched nonprime phases | Is any gain specific to the prime clock under the declared phase matching? |
| Scrambled structure | Does the association between crowding and parameter directions matter? |
| Effective scalar step | Can a gain be explained by changing effective step size while retaining the Lens direction? |

## Evidence and limits

Use the same model capacity, data splits, initialization, and exposure accounting
across arms. Training probes belong only to the training split. Charge their
Jacobian/curvature work, modulation, matrix solves, checks, and any scalar-control
calculation to the appropriate total. Preserve accuracy and loss curves against
both updates and elapsed time, plus final weights and failures.

Each baseline is interpreted within its declared learning-rate search and update
budget. A baseline that has not converged does not establish a time-to-target
speedup. A narrow or boundary-limited tuning grid is a limitation, not proof that
an optimizer is inferior. Validation chooses settings; test results must not
choose revisions, learning rates, or stopping thresholds.

[Adam](https://arxiv.org/abs/1412.6980),
[Shampoo](https://arxiv.org/abs/1802.09568), and
[SOAP](https://arxiv.org/abs/2409.11321) provide primary context for adaptive and
structured optimization. Their published headline numbers use different models
and workloads and cannot replace the matched trained baselines here.

This document specifies the design, not a successful result. The
[protocols](../protocols/) and saved artifacts determine the verdict. Paid/cloud
work and miniature-language-model progression remain stopped.
