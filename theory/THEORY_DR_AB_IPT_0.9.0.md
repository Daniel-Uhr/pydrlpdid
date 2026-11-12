# DR-AB-IPT: identification, regularization, and cluster inference

**Version:** 0.9.0 theoretical contract  
**Status:** proved below for a fixed, finite set of horizons and a
fixed-dimensional nuisance basis. The result does **not** establish optimality
of a penalty constant, dominance over IPT/IPW, or validity after data-driven
penalty selection.

## 1. Local LP-DiD experiment

Fix a horizon `h`. The LP-DiD stacking rule produces rows
`Z_irh=(Y_irh,D_irh,X_irh)` from independent clusters `i=1,...,G_h`; rows
inside a cluster may be dependent and a cluster may contribute more than one
row. Let `C_h=sum_ir D_irh`, and assume `C_h/G_h -> pi_h` with
`0<pi_h<infinity`. The target is the eligible-entry ATT

`tau_h = E[Y_irh(1)-Y_irh(0) | D_irh=1]`,

where the local outcome is the horizon contrast specified by LP-DiD. Under
consistency, no anticipation at the relevant reference date, the clean-control
rule, and conditional local parallel trends,

`E[Y_irh(0)|D_irh=1,X_irh]=E[Y_irh(0)|D_irh=0,X_irh]=m_0h(X_irh)`.

Write `p_h(x)=Pr(D=1|X=x)` and `omega_h(x)=p_h(x)/(1-p_h(x))`. The normalized
ATT score is

`psi_h(W;tau,m,p) = {D-(1-D)omega(X)}{Y-m(X)}-D tau`.

The population moment `E[psi_h]=0` identifies `tau_h` if either:

1. `m=m_0h` (outcome-regression route), for any integrable positive weight
   used for controls; or
2. `p=p_h` (propensity route), for any square-integrable `m`.

This is the ordinary augmented ATT identity applied to the precisely defined
LP-DiD local experiment. It is not, by itself, a new theorem.

## 2. Approximate inverse-probability tilting

Let `x` include an intercept and the declared finite-dimensional propensity
basis. Let `P_h` be positive semidefinite. Its diagonal is zero for the
intercept and pure calendar margins, and equals the empirical/population
variance of each penalized slope column. For `lambda>=0`, define

`Q_h(gamma,lambda)
 = E[(1-D)exp(X'gamma)-D X'gamma]
   + (lambda/2) gamma'P_h gamma`.

The first-order condition is

`M_h(gamma,lambda)
 = E[X{D-(1-D)exp(X'gamma)}]-lambda P_h gamma=0`.       (1)

The sample estimator replaces `E` by the local-row empirical mean. The
package's `AB-IPT` weights are `exp(X'gamma_hat_lambda)`. `DR-AB-IPT` inserts
those weights and a clean-control outcome regression into the augmented ATT
score above.

### Assumption AB

For every horizon in a fixed finite set `H`:

1. Clusters are independent; cluster sizes have a uniformly bounded
   `2+delta` moment; all within-cluster dependence is unrestricted.
2. Conditional local parallel trends and the stated support/clean-control
   construction hold. The treated share is bounded away from zero.
3. There is overlap: `epsilon <= p_h(X) <= 1-epsilon` almost surely.
4. The retained nuisance dimension is fixed. Regressors and relevant
   residuals have sufficiently high finite moments for a cluster CLT and a
   uniform law of large numbers.
5. On a neighborhood of the exact-tilting solution `gamma_0h`,
   `J_h(gamma)=E[(1-D)exp(X'gamma)XX']` is positive definite. The objective is
   coercive on the null space of `P_h`. These conditions exclude separation
   in unpenalized directions.
6. The outcome-regression estimator is a regular finite-dimensional
   M-estimator. Under the OR route it converges to `m_0h`; under the PS route it
   may converge to an arbitrary square-integrable pseudo-true function.
7. For the PS route, the propensity odds are correctly log-linear:
   `omega_h(X)=exp(X'gamma_0h)`.

Assumption 5 is substantive: ridge regularization of slopes cannot rescue
complete separation occurring solely in an unpenalized intercept/calendar
direction.

## 3. Existence, uniqueness, and perturbation

### Proposition 1 (unique regularized tilting solution)

Under Assumption AB.5, for every sufficiently small `lambda>=0`,
`Q_h(gamma,lambda)` has a unique minimizer `gamma_lambda,h`. Moreover,

`||gamma_lambda,h-gamma_0h|| = O(lambda)`,

and

`gamma_lambda,h-gamma_0h
 = -lambda J_h(gamma_0h)^{-1}P_h gamma_0h + o(lambda)`,

where the displayed sign uses the gradient convention
`grad Q=-M`.

**Proof.** The Hessian is

`nabla^2 Q = E[(1-D)exp(X'gamma)XX'] + lambda P_h`.

It is positive definite on the stated neighborhood. Coercivity gives
existence and strict convexity gives uniqueness. Define
`F(gamma,lambda)=grad Q`. At `(gamma_0h,0)`, `F=0` and
`partial F/partial gamma=J_h(gamma_0h)` is nonsingular. The implicit-function
theorem yields a differentiable solution path. Differentiating
`F(gamma_lambda,lambda)=0` at zero gives
`J_h gamma'_0 + P_h gamma_0h=0`, which proves the expansion. QED.

The same argument, together with a cluster uniform law, gives a unique sample
solution with probability approaching one and
`gamma_hat_lambda-gamma_lambda=O_p(G_h^{-1/2})`.

## 4. Double robustness and the penalty sequence

Let `tau_h(lambda)` denote the population augmented score evaluated at
`gamma_lambda,h` and the probability limit `m_h^*` of the OR fit. A direct
conditioning calculation gives the exact remainder

`tau_h(lambda)-tau_h
 = - E[(1-D){omega_lambda(X)-omega_0(X)}
             {m_h^*(X)-m_0h(X)}] / E[D]`,                 (2)

where `omega_lambda=exp(X'gamma_lambda,h)`. Equation (2) is a useful
substantive decomposition, but merely writing it does not imply dominance.

### Proposition 2 (what fixed and vanishing penalties identify)

Under Assumption AB:

1. **OR route.** If `m_h^*=m_0h`, then `tau_h(lambda)=tau_h` for every fixed
   finite `lambda` for which the moments exist.
2. **PS route.** If the log-linear propensity model is correct, then
   `|tau_h(lambda)-tau_h|=O(lambda)`. Thus `lambda_Gh -> 0` is sufficient for
   consistency even when the OR is misspecified.
3. **Root-cluster PS route.** If additionally
   `sqrt(G_h) lambda_Gh -> 0`, then the penalty bias is `o(G_h^{-1/2})`; the
   first-order law is the same as for exact DR-IPT.

**Proof.** Part 1 follows from (2). For parts 2 and 3, Proposition 1 and the
mean-value theorem for `exp(X'gamma)` imply
`||omega_lambda-omega_0||_2=O(lambda)` under the moment envelope. Apply
Cauchy--Schwarz to (2). Multiplication by `sqrt(G_h)` proves part 3. QED.

### Corollary 2.1 (package rate parameterization)

For the deterministic schedule

`lambda_Gh = c G_h^{-a}`, with `c>0`,

`a>0` gives PS-route consistency and `a>1/2` gives root-cluster equivalence to
exact DR-IPT. The 0.9.0 certified schedule therefore requires `a>1/2`.
No value of `c` is claimed to minimize finite-sample risk.

### Counterexample 1 (fixed penalty is not PS-robust)

Let `X` be scalar with two support points, let the true odds be
`exp(gamma_0 X)`, let `P gamma_0 !=0`, and choose an OR misspecification whose
error has the same sign as `omega_lambda(X)-omega_0(X)` on a set of positive
probability. Proposition 1 makes this weight difference nonzero for fixed
`lambda>0`; equation (2) is then nonzero. Hence fixed-penalty DR-AB-IPT is not
doubly robust in the usual union-model sense.

## 5. Asymptotic linearity and cluster inference

### Theorem 1 (conditional cluster inference)

Under Assumption AB, suppose the estimating equations for the OR,
regularized tilting coefficients, and two normalized residual means are
stacked exactly as in the implementation. For a fixed finite `H`:

1. Under a correct OR, fixed `lambda` is allowed and
   `sqrt(G_h)(tau_hat_h-tau_h)` is asymptotically normal with the sandwich
   influence function of the fixed-penalty stacked M-estimator.
2. Under a correct log-linear propensity model and possibly misspecified OR,
   use the deterministic schedule `lambda_Gh=cG_h^{-a}`, `a>1/2`. Then

   `sqrt(G_h)(tau_hat_h-tau_h)
    = G_h^{-1/2} sum_i Phi_ih + o_p(1)`,

   where `Phi_ih` is the exact-DR-IPT cluster influence function.
3. The cluster sandwich consistently estimates the pointwise covariance. If
   `H` is fixed, the joint vector satisfies a multivariate cluster CLT and a
   common cluster multiplier bootstrap consistently estimates the law of the
   maximum studentized statistic, subject to the same moment conditions.

**Proof.** Under the OR route, the regularized sample equations are smooth,
their population Jacobian is nonsingular, and the cluster M-estimation
expansion applies. Under the PS route, the sample estimator differs from its
unpenalized counterpart by `O_p(lambda_Gh)` by the sample implicit-function
argument. Proposition 2 makes this `o_p(G_h^{-1/2})`; Slutsky therefore gives
the exact-DR-IPT first-order expansion. Consistency of the cluster covariance
follows from the law of large numbers for cluster influence products. Stacking
finitely many horizons gives the multivariate result; the standard finite-
dimensional multiplier central limit theorem gives simultaneous bands. QED.

## 6. Scope and non-results

- The theorem is pointwise over a fixed-dimensional DGP class; it is not a
  uniform weak-overlap theorem.
- It does not cover a growing number of horizons or covariates.
- It does not validate a penalty selected after inspecting outcomes, balance,
  standard errors, or treatment effects. Such selection needs its own sample
  splitting or post-selection argument.
- Fixed `lambda>0` gives valid conditional M-estimation inference through the
  OR route, but not usual union-model double robustness.
- There is no universal MSE ordering: approximate balance can reduce weight
  dispersion and variance, or add enough imbalance bias to be worse than IPT,
  IPW, or RA.

These restrictions are part of the estimator's definition and must be
reported rather than hidden by the software.
