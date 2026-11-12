# LPDID equivalence and efficiency assessment for pydrlpdid 0.9.1

**Date:** 2026-11-12
**Status:** critical assessment; not a proof that the current package is semiparametrically efficient
**Scope:** relation between the attached equivalence documents, the current `pydrlpdid` implementation, and the methodological contribution of the DR-LPDID manuscript

## 1. Executive verdict

The equivalence program is useful and should inform the DR-LPDID article, but it does not by itself create a new efficient estimator for absorbing staggered adoption.

For absorbing binary treatment, Chen, Sant'Anna, and Xie (CSX) already derive the sequential conditional moment model, the efficient influence function, optimal conditional weighting across admissible pre-period and comparison-group moments, doubly robust plug-in estimation, and semiparametric efficiency. Rewriting that model in local-projection bridge coordinates can be an exact and valuable representation theorem. It is not a new efficiency bound, a new double-robustness result, or a new machine-learning extension.

The current `DRLPDID` implementation is not the CSX efficient system. It estimates one horizon-specific local stack at a time with a selected outcome-regression and weighting architecture. It does not construct the complete noncollinear vector of CSX primitive moments and does not estimate the covariate-specific conditional GLS weights that combine all admissible pre-periods and comparison groups. Consequently, version 0.9.1 must not claim to attain the CSX semiparametric efficiency bound.

The strongest possible new direction is nonabsorbing treatment. CSX assumes absorbing adoption. A path-indexed efficient system for sustained switch-ins, with repeated events, history-specific overlap, admissible path controls, a new tangent space, an efficient influence function, and joint inference, would be a genuinely different result. That result is not established in the attached documents or in version 0.9.1.

## 2. What the attached documents establish

The documents propose three layers of equivalence.

1. **Operator and score identities.** Under exactly aligned targets, support, controls, temporal bases, nuisance functions, normalization, aggregation, and rank conventions, several named DiD estimators can be written as local-projection operators or local DR scores.
2. **Coordinate equivalence with CSX.** The CSX sequential conditional moments are rotated into local-projection bridge moments, and the bridge moments plus generalized-propensity moments are transformed into the CSX augmented generated outcomes.
3. **Efficient-system representation.** After correct centering, the primitive score rows share the same conditional target signal. Conditional GLS then gives the same formula as the CSX efficient influence function.

The first two layers can be original representation results even when the underlying estimator is known. The third layer imports its global efficiency conclusion from the CSX tangent-space theorem. The phrase `Efficient System DRLPDID` is therefore a coordinate description of CSX under the maintained CSX model, not evidence that a different estimator has been discovered.

## 3. Claim-by-claim classification

| Proposed statement | Classification | Safe interpretation for the article | Additional requirement |
|---|---|---|---|
| `CS-NYT = LPDID-RW` under aligned cells and weights | Potential exact operator identity | A representation/equivalence result clarifying the LPDID estimand | Independent algebraic proof and numerical oracle tests under explicitly aligned conventions |
| Dube/Cengiz stack `= LPDID-VW` | Potential exact operator identity | LPDID reproduces the stacked-regression estimator when stack, support, omitted base, and OLS weights coincide | State that default samples and standard errors need not coincide |
| Sant'Anna--Zhao or CS cell DR score `= cell DRLPDID` | Direct score identity under aligned nuisances | The absorbing cell score is a local-coordinate form of an existing DR-DiD score | Do not claim a new DR property from relabeling the score |
| Cell-saturated DRLPDID `= CS-DR` | Direct aggregation consequence if every cell and outer weight is aligned | Useful benchmark and validation theorem | Prove equality of sample construction, nuisance fitting, normalization, and aggregation |
| CSX `= Efficient System DRLPDID` | Potentially useful representation theorem; efficiency itself is known | CSX can be represented as an efficient system of DR local-projection bridge scores | Preserve the distinction between an invertible coordinate map and a new EIF derivation |
| Plug-in CSX `= plug-in System DRLPDID` | Implementation identity, not a new estimator, if every ingredient is identical | A strong software validation target | Same primitives, nuisance estimates, covariance estimates, generalized inverse, trimming, and aggregation |
| Covariates, flexible nuisance learners, Neyman orthogonality, or cross-fitting in the absorbing CSX system | Known or directly anticipated by CSX | Implementation options, not methodological novelty | Rate, support, and sample-splitting conditions still need to be stated |
| Approximate balance inside one local DR score | Potential extension, but not closed by the equivalence map | A regularized local weighting method with a bias--dispersion trade-off | New asymptotic theory for the penalty, remainder control, and post-selection inference |
| Efficient path system for sustained switch-ins | Potentially new | A path-specific nonabsorbing extension rather than a reparameterization of CSX | New identification model, path overlap, primitive moments, tangent space, EIF, estimator, and inference |
| Joint influence functions for disagreements among equivalent/non-equivalent estimators | Potentially new diagnostic contribution | Decompose differences due to target, support, controls, bases, nuisances, and weights | Joint asymptotic linearity and covariance derivations |

No claim marked as a potential identity should be presented as established solely because a project registry labels a stage “closed.” That label records the state of the broader project; it is not external verification, publication priority, or package conformance evidence.

## 4. Audit of the CSX sign convention

The June 2025 main-paper display has an internal sign inconsistency. Equation (3.3) centers a generated outcome by subtracting the ATT contribution, while equation (3.10) displays a plus sign. An influence function must have mean zero. Under the definitions in the paper, the minus sign is the coherent centering. The attached document is justified in using the minus sign, but this is best described as resolving a typographical convention, not as a substantive theorem.

## 5. Relation to the current pydrlpdid estimator

### 5.1 What version 0.9.1 currently does

Version 0.9.1 provides horizon-specific LPDID and DRLPDID estimators with explicit support rules, absorbing and nonabsorbing designs, several propensity/balance constructions, cross-fitted nuisance estimation, cluster influence aggregation, scalar horizon aggregations, and pointwise or simultaneous inference.

The central local target is constructed from eligible entry/switch rows and clean controls at each horizon. Calendar-time terms and covariate functions can be pooled or saturated within that local stack. This architecture is not the complete CSX moment system.

### 5.2 What is missing for a CSX-efficient implementation

For each absorbing `ATT(g,t)`, a separate efficient-system implementation would need to:

1. enumerate every noncollinear primitive justified by the chosen parallel-trends model;
2. retain the relevant combinations of pre-treatment bases and comparison groups;
3. fit the required cohort-specific generalized propensity ratios and outcome regressions;
4. estimate the conditional covariance matrix of the primitive influence rows;
5. compute the covariate-specific GLS weights whose entries sum to one;
6. propagate first-step and estimated-weight uncertainty;
7. aggregate cell effects to event-study targets with the corresponding cohort-share contribution;
8. provide multiplier or cluster-bootstrap inference for the resulting joint path.

This should be a distinct estimator, for example `EfficientSystemDRLPDID`, rather than a hidden option in `DRLPDID`. A separate class would make the stronger PT-All model and the different information set visible to users.

### 5.3 Package claims that remain safe

The package may state that:

- its absorbing cell score nests or reproduces established DR-DiD scores under explicit alignment;
- its local-projection implementation makes horizon-specific support and switching rules operational;
- cross-fitting and approximate balance are available implementations of the local score;
- CSX is an efficiency benchmark for the absorbing model.

The package should not state that:

- `DRLPDID`, `dr-ipt`, `dr-ab-ipt`, or `dr-crossfit` is globally efficient under PT-All;
- cross-fitting is itself a new contribution;
- the CSX efficient estimator has already been implemented merely because the local score is doubly robust;
- the absorbing CSX result applies to switching treatments.

## 6. How the equivalence program can answer the referees

The equivalence map directly addresses the referees' concern that the article does not clearly separate inherited machinery from new content. It should be used to narrow, rather than expand, the novelty claim.

### 6.1 Absorbing adoption

The absorbing section should become a benchmark and validation section:

- state which LPDID estimators are operator-equivalent to CS, stacked regression, or cell DR-DiD;
- show the conditions under which equality holds and the exact channels that create disagreement;
- use CSX as the efficient reference under PT-All;
- compare all methods on the same cells, support, horizon weights, and target before presenting native-package estimates.

This reframing turns a referee objection into a transparent result: the paper tells readers when LPDID is only a different computation of a known target and when its support, nuisance pooling, or weighting changes the estimator.

### 6.2 Sustained switch-ins

The article's potentially independent contribution remains the nonabsorbing design. The equivalence analysis helps by showing exactly why the absorbing literature does not automatically deliver this case. However, the current manuscript still must resolve:

- whether the stated stabilization restriction imposes content beyond consistency;
- the precise path-specific untreated potential outcome;
- eligibility and overlap conditional on treatment history;
- the role of switch-outs, re-entry, repeated event rows, and changing horizon composition;
- the asymptotic regime and clustering when a unit contributes multiple events;
- whether the local DR score is efficient in any stated nonabsorbing model.

Without these results, the equivalence map improves exposition but does not cure the central identification criticism.

### 6.3 Approximate balance and cross-fitting

These extensions improve the estimator's practical scope, but they should not be used as substitutes for novelty:

- CSX already permits flexible nuisance estimation in its absorbing efficient score;
- cross-fitting is a route to valid nuisance estimation, not a new causal estimand;
- approximate balance can be substantively interesting only with explicit penalty asymptotics, overlap conditions, and an inferential treatment of tuning.

## 7. Recommended contribution architecture

### Minimum defensible article

1. **Equivalence and disagreement.** Establish a small number of exact, auditable identities for the absorbing design and a decomposition of why implementations disagree.
2. **Local DR formulation.** Present the horizon-specific DR score as a convenient representation, being explicit about which properties are inherited from DR-DiD.
3. **Sustained switch-ins.** Make the path-specific target, identifying assumptions, repeated-event dependence, and inference the main methodological contribution.
4. **Efficient benchmark.** Compare the absorbing implementation with CSX; do not label the current local estimator efficient.
5. **Evidence.** Use Monte Carlo designs with identical targets/support, correct and incorrect nuisances, weak overlap, reversals, re-entry, variable composition, and pointwise/simultaneous coverage.

This architecture could support a methodological paper if the switching identification and inference are proved cleanly. Without that proof, the project is better positioned as a unification, implementation, and empirical-comparison paper.

### More ambitious contribution

Develop `Efficient Path-System DRLPDID` for nonabsorbing treatment histories. The minimum theorem sequence would be:

1. observed-data equivalence between path-specific causal assumptions and a complete system of sequential conditional moments;
2. identification of the path-specific horizon ATT;
3. primitive doubly robust score representation;
4. characterization of all target-preserving combinations;
5. derivation of the efficient influence function in the new nonabsorbing model;
6. feasible cross-fitted estimator with estimated conditional covariance weights;
7. joint inference with repeated events clustered at the assignment unit or higher level.

This would be genuinely distinct from relabeling CSX, but it is not a minor version change to the existing estimator.

## 8. Implementation decision for 0.9.1

Version 0.9.1 records the current local estimator, switching selectors, corrected history recursion, reference nuisance learners, and updated documentation. It does **not** implement an efficient CSX system. The equivalence assessment is documentation for the next research gate and does not silently alter the 0.9.1 estimand or API.

Recommended next gate before version 0.10.0:

1. independently verify the attached rotation proofs line by line;
2. build finite-sample oracle tests for the claimed CS/LPDID and CSX/System identities;
3. decide whether `EfficientSystemDRLPDID` is a benchmark implementation or a manuscript contribution;
4. resolve the nonabsorbing identification critique before deriving a path-system EIF;
5. update the manuscript's contribution table so every proposition is labeled known, representation, implementation identity, or new result.

## 9. Bottom line

The equivalence ideas make the DR-LPDID article clearer and more honest. Their immediate value is to organize the literature, prevent overclaiming, define rigorous software oracle tests, and identify the exact boundary between absorbing and nonabsorbing designs. The absorbing `CSX = Efficient System DRLPDID` statement is best treated as a representation of an existing efficient estimator. The potentially publishable new econometric contribution lies in a rigorously identified and inferentially valid path-system extension for switching treatments, not in renaming CSX or adding machine learning to its already orthogonal score.

## 10. Sources audited

Project documents supplied for this assessment:

- `03e_csx_efficient_system_drlpdid_v0.5.md`;
- `canonical_equivalence_map_final_v0.3.md`;
- `project_stage_registry_v0.5.md`.

Primary external source:

- Chen, Sant'Anna, and Xie, *Efficient Difference-in-Differences and Event Study Estimators*, main paper and online appendix, including Lemma 3.2, Theorem 3.2, Section 4, and the appendix's Hausman/incremental-moment procedures.
