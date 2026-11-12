# DR-CrossFit for LP-DiD: orthogonality and cluster inference

**Version:** 0.9.0 theoretical contract  
**Status:** complete conditional theorem for a prespecified, cluster-cohesive
split and a fixed finite set of horizons. The result distinguishes
double-robust point identification from DML inference.

## 1. Target and score

For each horizon `h`, the declared LP-DiD stacking rule creates local rows
`W_irh=(Y_irh,D_irh,X_irh)` in independent clusters `i=1,...,G`. Multiple rows
from the same physical unit or coarser inference cluster remain dependent.
The target is

`tau_h=E[Y_irh(1)-Y_irh(0)|D_irh=1]`.

Under consistency, no anticipation, the clean-control rule and conditional
local parallel trends, define

`m_0h(x)=E[Y_irh(0)|D_irh=0,X_irh=x]`,
`p_0h(x)=Pr(D_irh=1|X_irh=x)`,
`pi_h=E[D_irh]`, and `omega_p(x)=p(x)/(1-p(x))`.

Use the Chang/AIPW ATT moment

`Psi_h(W;tau,m,p)
 = [ {D-(1-D)omega_p(X)}{Y-m(X)}-D tau ] / pi_h`.       (1)

The estimator implemented in 0.9.0 is the empirical ratio form

`tau_hat_h
 = sum_ir {D_ir-(1-D_ir)omega_p_hat(X_ir)}
          {Y_ir-m_hat(X_ir)} / sum_ir D_ir`,              (2)

with all nuisance predictions out of fold.

## 2. Identification and the exact remainder

### Lemma 1 (union-model identification)

For arbitrary square-integrable `m` and overlap-respecting `p`,

`E[Psi_h(W;tau_h,m,p)]
 = - E[(1-D){omega_p(X)-omega_0(X)}
             {m(X)-m_0h(X)}] / pi_h`.                     (3)

Consequently, the moment identifies `tau_h` if either `m=m_0h` or `p=p_0h`.

**Proof.** Conditional on `X`, replace the untreated residual mean among
controls by `m_0h(X)-m(X)` and the treated residual mean by
`m_0h(X)-m(X)+E[Y(1)-Y(0)|D=1,X]`. Use
`(1-p_0)omega_0=p_0`, subtract `pi_h tau_h`, and collect terms. QED.

### Lemma 2 (Neyman orthogonality)

At `(m_0h,p_0h)`, every square-integrable Gateaux derivative of the population
moment in either nuisance direction is zero.

**Proof.** Differentiate (3). Each first derivative contains the other
nuisance error, which is zero at the truth. QED.

## 3. Cluster-cohesive cross-fitting

Partition the `G` independent inference clusters into a fixed number `K>=2`
of folds before estimating any nuisance. Every local row belonging to one
cluster receives the same fold, and the same allocation is reused across all
horizons. For a held-out fold, estimate `p_0h` on event and clean-control rows
from the other folds and `m_0h` on their clean-control rows. Predictions for a
row are therefore functions only of clusters outside its fold.

This requirement rules out row-wise splitting, which would leak the same
unit's outcomes into training and evaluation. If a coarser level is declared
for inference, that coarser level is also the fold member.

## 4. High-level conditions

For each horizon in a fixed finite set `H`, assume:

1. Clusters are iid or independent with a Lindeberg cluster array; within-
   cluster dependence is unrestricted. Cluster sizes and score envelopes have
   uniformly bounded `2+delta` moments.
2. The LP-DiD identification assumptions in Section 1 hold and
   `epsilon <= p_0h(X) <= 1-epsilon`; `pi_h` is bounded away from zero.
3. The fold count is fixed, no cluster crosses folds, and every training
   complement contains event and clean-control support.
4. Conditional on the training complement, the out-of-fold learners obey

   `||p_hat_h-p_0h||_2=o_p(1)`,
   `||m_hat_h-m_0h||_2=o_p(1)`,
   `||p_hat_h-p_0h||_2 ||m_hat_h-m_0h||_2=o_p(G^{-1/2})`,   (4)

   uniformly over the finite `H`, together with bounded `2+delta` prediction
   moments. Propensity predictions remain in `[epsilon,1-epsilon]` with
   probability approaching one. If explicit clipping is used, the estimand is
   unchanged only when the truth lies inside the clipping interval.
5. The prespecified learner templates and their hyperparameters do not use
   held-out outcomes or treatment-effect estimates. The theorem does not
   cover post hoc learner selection on the reported event-study path.

## 5. Main theorem

### Theorem 1 (asymptotic linearity for a fixed horizon set)

Under Sections 1, 3 and 4,

`sqrt(G)(tau_hat_h-tau_h)
 = G^{-1/2} sum_i Phi_ih + o_p(1)`                         (5)

jointly for `h in H`, where `Phi_ih` is the sum within cluster `i` of the
oracle row score in (1), with the ratio-normalization term included. Hence the
finite vector of estimates is asymptotically normal.

**Proof.** Write (2) as a ratio and expand its denominator around `pi_h`.
Conditional on training folds, the held-out empirical-process term for the
first-order nuisance perturbation has mean zero by cross-fitting and Lemma 2;
its variance is `o_p(1)` under the `L2` consistency and cluster moment
conditions. Lemma 1 bounds the conditional drift by a constant times the
product in (4), hence by `o_p(G^{-1/2})`. The remaining term is the oracle
cluster score. The cluster Lindeberg CLT yields (5). Because `H` is finite,
the componentwise remainders are jointly negligible and the Cramer--Wold
device gives the vector result. QED.

### Corollary 1 (cluster sandwich and multiplier bands)

Let `Phi_hat_ih` be the cluster sum of the out-of-fold score, centered by the
estimated ratio as in the implementation. The empirical cross-product of
these cluster contributions consistently estimates the pointwise and joint
covariance. With a common mean-zero, variance-one cluster multiplier across
horizons, the conditional law of the maximum studentized statistic converges
to its sampling law. Rademacher, Mammen and Webb multipliers satisfy the
required fixed-dimensional moment conditions.

**Proof.** The estimated influence differs from the oracle influence in
mean-square by `o_p(1)` under (4). Apply the cluster law of large numbers and
the fixed-dimensional multiplier CLT. Reusing one multiplier per cluster
preserves cross-horizon covariance. QED.

## 6. What “doubly robust” does and does not mean

Equation (3) gives **point-consistency double robustness**: if one nuisance is
exactly correct, the population score identifies the ATT even if the other is
misspecified. The generic machine-learning inference theorem is different:
conditions (4) require both nuisance estimates to approach their truths at a
sufficient product rate. Root-`G` inference with one globally misspecified
nuisance requires a separate parametric union-model expansion and is not
claimed by `dr-crossfit`.

This distinction is mandatory in documentation and empirical reporting.

## 7. Absorbing and switching designs

The proof is unchanged after the local experiment has been correctly built.
For absorbing adoption, `D_irh` marks eligible first treatment and controls
remain clean over the declared window. For nonabsorbing `first_entry`, an
event requires entry at `t` and a control must satisfy the package's stable
history/future rule, including `D_{t-1}=0` where required. For sustained
switch-ins, the stabilization window is part of support. The theorem targets
only the ATT over supported eligible entries; it cannot repair an incorrectly
constructed comparison set.

## 8. Counterexamples and limits

1. **Row-wise folds.** If repeated rows from one cluster occur in training and
   evaluation, a learner can memorize the cluster effect. The conditional
   independence step in Theorem 1 fails even if predictive loss looks good.
2. **One consistent nuisance is not generic DML inference.** Let the OR be
   correct but estimated slowly and let the PS converge to a wrong limit. The
   point score remains centered, but the product with the nonvanishing PS
   error need not be `o_p(G^{-1/2})`; (5) can fail.
3. **Invisible lack of overlap.** Clipping a true propensity outside the
   declared interval replaces the true odds. With a misspecified OR, equation
   (3) then has nonzero drift.
4. **Sparse long horizons.** Cross-fitting cannot create support. If a fold's
   training complement lacks events or controls, the estimator is undefined;
   reducing folds or shortening horizons changes feasibility, not the
   identification assumptions.

The result covers a prespecified split and fixed `H`. Repeated-split
aggregation, growing-horizon bands, learner selection after inspecting
effects, and weak-overlap asymptotics require additional theory.
