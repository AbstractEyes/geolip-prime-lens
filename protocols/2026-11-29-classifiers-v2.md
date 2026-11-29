# Classifier protocol v2 — 2026-11-29
Registered before any classifier tuning or held evaluation. The v1 toy remains
immutable at c0bf1c3d2291ba9a4e7efaa7dc990f04815c6c81.
Scope update: test both Lens and PrimeLens on a real small classifier. The toy
prime-specific null remains recorded; it does not prohibit this authorized test.
No miniature LM, paid compute, Hub write, secret access, or other-project edits.

## Dataset, model and split
Use sklearn.datasets.load_digits: 1,797 grayscale 8x8 images, 64 features, ten
classes, pixels 0..16. This is sklearn's packaged UCI subset, not MNIST and not
the original UCI training/testing benchmark. No data download.
X=raw_pixels/16.0, float64. No pooling, PCA, augmentation, dropout, BN, weight
decay or gradient clipping. Cross-entropy softmax classifier with 64 inputs,
six tanh hidden units, ten outputs. All 460 parameters, including hidden weights,
are trained. This is an ordinary MLP, not an Aleph encoder.
U shape(6,65) contains per-neuron incoming weights plus bias; V shape(10,7)
contains per-class readout weights plus bias. Flatten U then V.
Weight Gaussian standard deviations sqrt(2/(64+6)) and sqrt(2/(6+10)); biases zero.
Initialization and minibatch orders are identical across methods for each seed.
Split indices with stratified sklearn train_test_split, random_state314159:
train60% (1078), dev20% (359), test20% (360), second half-split seed314160.
Use exactly32 training-only curvature/structure probes, stratified with seed24680.
Save indices, dataset SHA-256, exact shape/class counts and global (sample,class)
anchor identities. Test metrics are never called during tuning.
Training minibatches64, shuffled each epoch with seed+210000; retain the last
smaller batch. Initial weights use seed+110000. Clock uses seed+310000.
Seeds: tuning301,302; held401,402,403,404,405; repeat401 twice more.

## Curvature and structural mechanism
Partition parameters into blocks [0:130],[130:260],[260:390],[390:460]:
three pairs of hidden neurons and the complete readout. Cross-block curvature is
discarded. This is a declared small-block approximation, not full-network exact GGN.
For each block on the32 fixed probes:
G_b=mean_examples J_b^T (diag(p)-p p^T) J_b.
This equals model-label Fisher on those inputs, not observed-label empirical Fisher.
Lens alpha0 is exactly ordinary damped block GGN/Fisher with the same probes and
refresh schedule. Prove/test equivalence; report one arm, not two competing methods.
Damping delta_b=.1*max(trace(G_b)/dimension,1e-6); symmetrize roundoff, refuse
substantive negative eigenvalues below -1e-8*max(1,lambda_max). Clip final eigenvalues
to [1e-10,1e6], recording clips. Cache factors and refresh B every five updates.
This reuses information and never charges an oracle as a free operation.

For modulation use centered model logits z_ic=f_ic-mean_class(f_i).
Their Jacobians are centered across classes too. This removes the softmax common-
logit gauge. They are current, model-consumed coordinates; no parameter-space
vector is injected from a different dimensional space.
There are320 fixed scalar probe/class anchors. Build the exact v1 matched prime/
nonprime clock over these320 identities, not over a larger clock that is sliced.
Crowding: average Gaussian affinity, self excluded, bandwidth .5.
u_ib=J_ib/max(||J_ib||,1e-12). T_b=mean_anchors(w_i*u_ib*u_ib^T).
S_b=(T_b-tr(T_b)I/d_b)/max(Frobenius_norm,1e-12), per block.
w_i=c_i*cos(t*frequency[id_i]+phase[id_i]); alpha=.2.
M_b=B_b^(1/2) exp(alpha*S_b) B_b^(1/2); direction is inverse action.
Current consumer/J/crowding/S every update, B every5. Count all probe, pullback,
assembly, factor, solve, diagnostic and validation cost. Pairing two hidden units
allows genuinely changing normalized directions; readout directions change as the
hidden representation changes. Normalization/alpha remain explicit and continuous.
Prime-ID assignment is a seeded clock convention, not an established physical law.
Nonprime frequencies match range/mean/RMS and Frobenius amplitude by the v1 rule.
Scrambled permutes crowding attachment by stable IDs while retaining directions,
clock, base B and normalization. Scalar uses the whole-vector ratio
c=(g^T d_prime)/(g^T d_lens), then c*d_lens, charging full prime construction.
Arms: pure Adam(beta1=.9,beta2=.999,epsilon=1e-8,wd=0);
block GGN/Fisher (Lens); PrimeLens; matched Nonprime; Scrambled; Scalar.
No line search, trust-region rescue or unlogged fallback. Any numerical failure
retains its last finite checkpoint and reason and disqualifies that run.

## Dev tuning, fixed horizon, and target
All arms use240 updates and identical data order. Measure dev at0, every10 updates,
and240. Train to the fixed endpoint even after first reaching target, unless failed.
Common target is dev accuracy>=.85 AND dev cross-entropy<=.5. Record first measured
crossing; no interpolation between checks. Save target and final parameters.
Tune six learning rates [.001,.003,.01,.03,.1,.3] for every arm on both tuning seeds.
Order candidates by: numerical failures, target misses, median target updates
(misses241), median final dev cross-entropy, then negative median final dev accuracy.
Tie-break by smaller learning rate. Select by dev only, never held/test results.
If ANY selected arm lies at a grid endpoint, expand the COMMON grid for ALL arms
in the relevant direction; maximum two rounds. Upper extensions [1,3], then[10,30];
lower extensions [.0001,.0003], then[.00001,.00003].
If both edges win, extend both, retaining all previous trials. Stop after two rounds;
record any remaining boundary optimum as a limitation, not a global optimum.
Lock selected settings, source/implementation/protocol/split hashes and the completed
tuning manifest before held runs. Changed locks are refused.
Held seeds run every arm once; repeat seed401 twice with separately shuffled arm
execution order. No held-seed hyperparameter or model changes.

## Metrics, timing, memory and failures
Timer starts before model/optimizer/clock initialization. Time-to-target includes
every preceding training, metric, probe, validation and bookkeeping operation.
Per-component timers and evaluation/example counts are retained. Shared dataset
loading/splitting and disk serialization are excluded only from per-run timers;
full phase wall time includes them. Keep update/time curves and all failures.
Final held test loss/accuracy are measured after fixed training, and target-
checkpoint test metrics are read only afterward; neither chooses an update.
Record those held-evaluation costs in total run time, separately from target time.
Also report final train/dev loss and accuracy, parameter count, gradient and probe
calls, curvature refreshes, factor/solve calls, instability, norm/finite/SPD flags,
normalization floors, clip/fallback counts, and peak process RSS if available.
Failures include nonfinite values, substantive non-SPD curvature, CE>100, parameter
norm>1e6, or resource deadline. No successful time-to-target assigned to censored
or failed runs; endpoint metrics remain visible.

## Gates and stopping bars
A practical target-time gain needs >=10% faster in BOTH updates and full measured
target time on >=4/5 successfully paired held seeds. Failed/missing pairs are
nonwinning. Median paired gains on each axis must exceed
max(repeat relative range, paired-seed gain range), as in v1.
Repeat range=(max-min)/median across three seed401 runs, max across the two arms.
Quality at fixed240 updates must also hold: treatment test accuracy no more than
one percentage point below control on>=4/5 seeds, mean difference>=-.005, and
median test-CE ratio<=1.02. Missing paired/repeat support is inconclusive.
Lens tested against Adam. Prime-specific claim requires the gates versus Lens AND
matched Nonprime, plus Scrambled and Scalar for directional attribution.
A Prime/Adam gain alone is not a prime-specific effect. All controls/negative
results remain reported. A classifier win does not authorize an LM stage.

## Resources and provenance
CPU float64, one BLAS/OpenMP thread; use existing Python3.11.4 / NumPy1.26.4 /
sklearn1.5.1 / scipy1.11.4 through an isolated project venv, no global installs.
Synthetic timing-only pilot and apparatus tests first, no classifier accuracy pilot.
Maximum phase wall budgets: tuning1200s, held300s, repeat180s; pilot/verification
under120s active compute. Check deadlines within training, write partial evidence,
then stop; incomplete tuning blocks held evaluation. Total<30min active local compute.
Aim process RSS<1GB, stop if measured RSS exceeds1GB; artifact budget256MB.
Ship code checkpoint before accuracy runs. Save all final/target weights, configs,
splits, trials, raw curves, losses/accuracies, counters, environment and hashes.
No deletion/overwriting of previous runs. Use a new output directory per phase.
Pin source/protocol and publish only safe code, docs and synthetic/model result
artifacts to AbstractEyes/geolip-prime-lens. Do not upload the dataset itself.
Prepare a separate classifier Mac handoff. Independent v1 Mac toy replication
continues; it does not block this explicitly authorized classifier stage.

Primary context (not matched numerical benchmarks):
https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_digits.html
https://arxiv.org/abs/1412.6980
https://arxiv.org/html/1412.1193v11#S9.SS2