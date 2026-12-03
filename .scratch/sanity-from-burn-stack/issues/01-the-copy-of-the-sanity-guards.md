# 01: The copy of burn-stack's sanity guards

Status: needs-triage
Blocked by: None
Spec: none. From the docs overhaul spec, `.scratch/docs-overhaul/spec.md`
(Implementation Decisions, "The ticket of burn-stack's sanity guards").

**The facts.** `utils/sanity` holds the NaN and Inf guards (`sanity`, alias
`san`, and `sanity_nan`), behind the `check-nan` and `check-inf` features. The
same guards are in burn-stack as `burn_stack::modules::sanity`, which this repo
can reach through burn-mamba (`burn_mamba::burn_stack`). Phase B
(`.scratch/bump-burn-mamba-main/`) left the copy in place, because the guards
are not about gradients. Phase B also changed the local guards to check a plain
copy of the tensor (`inner()`), so the two copies can differ now.

**The open question.** Replace the local copy with the burn-stack module, or
keep it. Before the triage, compare the two:

- the behavior on an autodiff tensor (a plain copy, or the tensor as given)
- the feature names that switch them on, and how burn-mamba forwards them
- each call site and each test of this repo that uses the local guards

A decision to keep the copy states why the burn-stack module does not fit.
