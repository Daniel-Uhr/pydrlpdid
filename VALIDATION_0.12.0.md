# Validation of pydrlpdid 0.12.0

The local source is based on the 0.11.3 release commit `0499924`.
The initial development build passed 178 tests across four batches on Python 3.10.
The coverage includes the public absorbing and switching pathways, observed
reentries, clustered influence, multiplier and bootstrap inference, and the
historical 0.11.3 specifications requested explicitly.

In the Callaway–Sant'Anna `mpdta` panel, with the same risk sets and covariates
and CR0, the fully interacted public call reproduced the locally normalized
cellwise fit. The impact estimate was −0.020144, and the one-year estimate was
−0.054730. The explicit legacy option reproduced the 0.11.3 estimates and
standard errors at all compared horizons.

The tests also verify that the fully interacted score fails explicitly for
separation, leaves later supported horizons estimable, and matches separate
cohort fits when controls and treated entries recur across cells. In the
Bacon stress fixture the profiled fallback for regularized tilting verifies
the original penalized score and the same calendar margins for AB-IPT and
DR-AB-IPT in the horizon where the original optimizer failed.

## CrossFit propensity basis

The updated 0.12.0 distribution exposes the propensity basis in both the
grouped inner selection and the outer prediction. The implicit CrossFit
default is the previous cohort-indicator basis. The outcome basis remains
independently configurable. The Chang score retains its normalization by the
number of eligible entries.

- The complete source test suite passed 181 tests on Windows with Python 3.10.
- Sixteen checks against the pre-update 0.12.0 wheel reproduced the event
  studies, cluster influence functions, covariance matrices, and local
  samples exactly. They cover absorbing adoption and switching for six
  existing non-CrossFit adjustments and the previous CrossFit defaults
  with fixed learners and nested candidate selection.
- A fresh installation of the updated wheel outside the checkout produced
  finite estimates and standard errors with both nuisance bases interacted
  and grouped candidate selection, in absorbing and re-entry test panels.
- The twelve runtime modules in the wheel and source archive matched the
  project sources.

The public distribution and its SHA-256 checksums are attached to the
[v0.12.0 release](https://github.com/Daniel-Uhr/pydrlpdid/releases/tag/v0.12.0).
The archived V29 replication wheel has SHA-256
`a0615a5a399bd1045dc6aa56e07843a4e0ed033d4594b9f563ab0ca60808b622`.
The earlier artifact is the one recorded in the definitive V29 simulation
manifest.
