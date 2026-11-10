# Focused Novelty Audit: Global Empirical-TV Sets and Adaptive Multi-Action Frontiers

**Date:** 2026-11-10
**Status:** `STANDARD_DRO_COROLLARY_UNLESS_STRENGTHENED`
**Scope:** prospective result only. The manuscript, release PDF, and experiments were not modified or run. The paper remains independent from PIVOT/ICLR.

## Finding

For a finite alphabet of complete action slates, the proposed combination of
(i) a global empirical total-variation (TV) confidence ball, (ii) data-adaptive
selection among multi-action policies, and (iii) a robust-coverage comparison
at an inflated ambiguity radius is mathematically sound under its stated
full-information and positivity assumptions. Its proof is a direct composition
of the Weissman finite-alphabet empirical-TV inequality, triangle inequality
for TV balls, monotonicity of robust objectives, and empirical DRO
optimization. No direct source among Conformal Thinking, UCCI, CR²/CRC,
DeCCaF, SCoRE, Yu--Liu, or SHIFT-JEV appears to state this exact package for
the same event-level TV conditional-risk estimand. But the proposed theorem is
still a **standard finite-support DRO/concentration corollary**, not an
established novel theorem. The combined statement should be treated as a
useful certification result and a clean application of robust confidence sets.

The full action-slate assumption is scientifically important because it
specifies the information regime and prevents unsupported counterfactual
claims. It is not, by itself, a new identification theorem. The current
frontier depends on each policy's induced outcome law, not on cross-action
potential-outcome dependence. Full-slate observation is sufficient for the
global empirical-TV construction, but it is stronger than needed to evaluate
fixed policies when policy-specific outcome laws are otherwise identified.

## The proposed global-TV theorem

Let (Z_1,\ldots,Z_n\) be iid observations from a law (P) supported on a
**known** finite alphabet of size (H), and let \(\widehat P_n\) be the
empirical law. With TV defined as \(\sup_A|P(A)-Q(A)|=\frac12\|P-Q\|_1\),
the finite-alphabet inequality of Weissman et al. gives

\[
\Pr\{\operatorname{TV}(\widehat P_n,P)>\eta_n\}\leq\delta,
\qquad
\eta_n=\min\!\left\{1,
\sqrt{\frac{\log((2^H-2)/\delta)}{2n}}\right\}.
\]

On the event \(\operatorname{TV}(\widehat P_n,P)\leq\eta_n\), TV-ball
inclusion gives, simultaneously for every policy \(\pi\), every measurable
bounded policy outcome function \(f_\pi\), and without a union bound over
policies,

\[
\mathcal B(P,\rho)\subseteq\mathcal B(\widehat P_n,\rho+\eta_n),
\qquad
\mathcal B(\widehat P_n,\rho+\eta_n)\subseteq
\mathcal B(P,\rho+2\eta_n),
\]

with radii clipped at one. Hence an empirical policy feasible for every robust
risk/cost constraint on \(\mathcal B(\widehat P_n,\rho+\eta_n)\) is truly
feasible on \(\mathcal B(P,\rho)\). For any candidate \(\pi^\star\) feasible
at the stricter true radius \(\rho+2\eta_n\), it is feasible for the
empirical problem. If \(\widehat\pi\) maximizes empirical worst-case coverage
over the empirical feasible set, then

\[
C^{P}_{\rho}(\widehat\pi)
\;\geq\;
C^{\widehat P_n}_{\rho+\eta_n}(\widehat\pi)
\;\geq\;
C^{\widehat P_n}_{\rho+\eta_n}(\pi^\star)
\;\geq\;
C^{P}_{\rho+2\eta_n}(\pi^\star).
\]

Taking the supremum over policies feasible at \(P,\rho+2\eta_n\) yields the
radius-perturbed oracle comparison

\[
C^{P}_{\rho}(\widehat\pi)\geq
F^{P}_{\rho+2\eta_n}(\alpha,B).
\]

This is not an additive regret bound against \(F^{P}_{\rho}(\alpha,B)\).
The stricter comparator can lose feasible policies when a risk or compute
constraint lies near its boundary. To claim additive regret, the result needs
explicit risk/cost margins, a continuity modulus for the frontier, or another
condition controlling how the feasible set changes with \(\rho\). Without
such a condition the shifted-radius guarantee can be vacuous, even though its
coverage statement is valid.

For conditional risk \(R_\rho(\pi)=\sup_{Q\in\mathcal B(P,\rho)}
E_Q[A_\pi L_\pi]/E_Q[A_\pi]\), the argument also requires positive accepted
mass uniformly over the relevant balls. A sufficient condition at radius
\(r\) is \(E_P[A_\pi]>r\), because the TV lower bound gives
\(\inf_{Q\in\mathcal B(P,r)}E_Q[A_\pi]\geq E_P[A_\pi]-r>0\).
This positivity condition must be part of the feasible set and of the oracle
comparator, especially at the inflated radius.

## Why the result is a standard corollary

1. **Concentration step:** the Weissman inequality controls the empirical law
   in TV on a finite alphabet. It is uniform over all bounded functions, so
   data-dependent policy selection adds no separate multiplicity term.
2. **Robustness step:** triangle inequality expands/shrinks the ambiguity
   radius by \(\eta_n\). This is the standard confidence-set-to-DRO transfer:
   optimize against the empirical law plus the statistical radius.
3. **Oracle step:** empirical optimality plus the two ball inclusions compares
   the selected empirical optimizer to any policy feasible at the inflated
   true radius. This uses no new selection lemma.
4. **Multi-action step:** each frozen policy induces a bounded function of the
   observed slate. Uniform TV control applies to all such functions
   simultaneously; action count changes the slate alphabet size and
   optimization complexity, not the proof principle.

The exact selective-risk ratio can be handled by a support-function root or by
the equivalent family of inequalities \(E_Q[A_\pi(L_\pi-\alpha)]\leq0\),
provided accepted mass stays positive. That embeds the ratio constraint into
the same robust expectation argument. This is a useful TV-specific
specialization but is not, by itself, a new concentration or DRO theorem.

The finite-alphabet rate is also an important practical limitation. Since
\(\log(2^H-2)\) is approximately \(H\log 2\), \(\eta_n\) scales like
\(\sqrt{H/n}\). For a slate containing continuous contexts, model outputs,
latencies, or long trajectories, the exact support may be enormous or
infinite; then the empirical TV confidence ball is vacuous (for nonatomic
\(P\), empirical and population laws have TV distance one almost surely).
Discretizing the slate changes the estimand and requires a within-cell loss
and cost bound. For a moderate finite policy class of size \(M\), scalar
simultaneous concentration often has a much better \(\sqrt{\log M/n}\) rate.
The global-TV route is attractive mainly when the slate alphabet is genuinely
small and the policy class is very large or selected adaptively.

## Full action slate: what is and is not identified

The proposal observes a unit-level tuple such as
\(Z=(S,(A_j,L_j,K_j)_{j\in\mathcal J})\): context plus each action's
completion, loss and cost. Each request/task episode remains one iid unit;
the action outcomes are paired components of that unit, not independent
replicates.

This is a **full-information observation assumption**. In simulation or
replay, every fixed action can often be run on each request, making the slate
available. In action-only logs, the joint law of potential outcomes is not
identified from the selected action alone. Recovering policy values then
requires a valid logging design and assumptions such as consistency,
conditional exchangeability/randomization, positivity for every action a
policy may choose, and correct treatment of logging propensities. Even then,
the complete joint slate law generally remains unidentified.

For a fixed deterministic policy \(\pi(S)\), however, robust utility under an
unrestricted TV ball on the slate depends only on its induced observable
outcome \(T_\pi(Z)=(S,A_\pi,L_\pi,K_\pi)\). TV contracts under measurable maps.
Conversely, any law within TV radius \(\rho\) of the induced marginal can be
lifted to the slate by retaining \(P(Z\mid T_\pi(Z))\), with the same TV
distance. Thus, under this unrestricted ambiguity model, the fixed-policy
robust value is equivalent to a policy-specific TV ball around the induced
outcome law. Cross-action potential-outcome dependence is not what makes the
fixed-policy envelope identifiable or sharp.

The global full-slate empirical-TV route uses the shared iid slate records to
obtain one confidence event covering every policy at once. A potentially
cleaner alternative for a finite fixed policy class is to estimate each
policy's induced law or bounded risk/coverage/cost moments and use simultaneous
concentration. Under action-only feedback, use a randomized logging design or
OPE/semiparametric bounds and state its overlap assumptions; do not claim to
have estimated the full slate TV distance. If the deployment adversary is
restricted to coherent changes of a shared latent context or shared action
mechanism, then dependence across slate components can matter, but that is a
different ambiguity class and requires a new definition and proof.

Therefore, full-slate availability is a valuable scope boundary and a
reproducibility requirement. It does **not** establish a new identification
theorem. A possible new theory direction would compare minimax certification
rates under full-slate observation and logged action-only feedback, or derive a
sharp bound for an explicitly coherent action-dependent shift class. Neither
result is present in the current candidate theorem.

## Comparison with the requested direct precedents

| Work | What it already covers | Difference from this candidate | Novelty consequence |
|---|---|---|---|
| **Conformal Thinking** (Wang et al., ICLR 2026) | Selects early-stopping hyperparameters on held-out data using distribution-free finite-sample risk control, then chooses among risk-feasible settings to reduce compute. It explicitly frames reasoning as risk versus token budget. | Exchangeability/calibration-based stopping; no global finite-alphabet TV confidence ball, arbitrary multi-action full slate, or worst-case conditional ratio over a TV neighborhood. | Directly rules out “first finite-sample risk-controlled compute frontier.” A TV-ball specialization remains a model difference, not automatically new theory. |
| **UCCI** (Kotte, 2026 preprint) | Calibrates per-query error probability and proves cost-optimal cascade thresholds under its assumptions; compares against conformal and learned routing baselines. | Two-route cascade and calibrated error/cost model; not arbitrary event-level TV DRO or a shared full-slate empirical confidence set. | Cost-optimal risk-aware routing and threshold selection are established. The new paper must isolate the TV uncertainty object. |
| **CR² / CRC** (Angelopoulos et al., *Conformal Risk Control*, 2022; interpreted here as CRC) | Finite-sample risk control after calibration-data threshold selection; TV shift degradation for bounded risk; simultaneous/multiple-risk extensions. | Does not give the proposed global empirical-TV ambiguity set over a joint action slate or the radius-perturbed multi-action robust-coverage oracle. | Threshold tuning, finite-sample risk control, shift degradation and multiple-risk correction are prior art. Do not present the new theorem as first risk control after adaptive selection. If “CR²” denotes a different paper, its exact citation remains to be supplied. |
| **DeCCaF** (Alves et al., TMLR 2024) | Cost-sensitive learning to defer among multiple experts, with workload/capacity constraints and learned assignment. | Expected supervised loss/workload optimization, not finite-sample distributionally robust selective-risk certification under global TV. | Multi-action routing and cost/workload allocation are established. The contribution cannot be “first multi-expert constrained assignment.” |
| **SCoRE** (Bai & Jin, 2026 preprint) | Finite-sample selective deployment risk and utility/acceptance optimization; risk-reward ranking structure. | Exchangeability or weighted shift, not arbitrary global TV over action slates; not a compute-cost frontier. | Selective risk/coverage optimization and learned selection after calibration are direct prior art. TV is a robustness specialization. |
| **Yu--Liu** (2026 preprint) | Adaptive finite-grid joint certificate for selected ratio risk, acceptance floor, utility lower bound, and an oracle comparison. | Exchangeable calibration, without the candidate global TV ball or multi-action operational compute constraint. | Strongest overlap for adaptive selection plus joint certificate/oracle comparison. A radius-inflated DRO oracle is different in shift model but plausibly a standard robustification of the same structure. |
| **SHIFT-JEV** (Saeed et al., 2026 preprint) | Split calibration, per-regime Learn-then-Test abstention thresholds and a held-out gain gate for continual adaptation. | Regime-wise selective thresholds and empirical/registered shift handling, not a global empirical TV confidence set over a full slate or cost-constrained frontier. | Split calibration, regime-specific abstention and gain-gated adoption are established protocol elements. Exact event-level TV sharpness remains distinct. |

The precise source versions and hashes for Conformal Thinking, UCCI and
DeCCaF are listed in
`research/risk_coverage_compute_novelty_audit_20261110.md`. SCoRE, Yu--Liu and
SHIFT-JEV versions/hashes are in
`research/finite_frontier_novelty_comparison_20261110.md`.

## Defensible wording

If the theorem is retained, describe it as:

> Under a known finite support for the full unit-level action slate, a
> Weissman confidence ball and TV-ball inclusion yield a simultaneous
> finite-sample certificate for data-adaptively selected policies. The
> selected policy is feasible at the declared TV radius and its robust
> coverage dominates the feasible oracle at a radius inflated by twice the
> empirical-law confidence radius.

Immediately disclose that this is a standard finite-support DRO/concentration
composition; the oracle comparison is against the more conservative inflated
radius, not the original frontier; and the bound is useful only when the full
slate support is small enough that \(\eta_n\) is nonvacuous.

Do not call it:

- the first multi-action finite-sample risk/coverage/compute frontier;
- a new distribution-free selective-prediction theorem;
- an additive oracle regret bound against the radius-\(\rho\) frontier;
- an identified full-slate model from action-only logs; or
- evidence that the full-slate assumption solves counterfactual action
  evaluation in general.

## Decision and possible path to genuine novelty

The current Candidate D is valid as an **application theorem** if all
assumptions and the shifted-radius comparator are explicit. Its novelty is
not established and the standard-corollary explanation is compelling. The
current package does not meet a Featured-level theory bar on this result alone.

To reopen novelty, a future theorem would need to add more than the global-TV
confidence ball. Plausible but unproved directions include:

1. A sharp joint frontier for an **action-dependent, coherent** shift class
   where one adversarial perturbation must affect actions consistently, with
   a matching lower bound and a strict improvement over per-policy TV balls.
2. A minimax comparison of full-slate versus action-only feedback, including
   positivity/propensity conditions and the price of adaptively selecting a
   routing policy.
3. A nonvacuous oracle-regret theorem under explicit margin or frontier
   regularity assumptions, with a matching lower bound showing the radius
   inflation is necessary or optimal.

No one of these is established here. The honest current state remains
`STANDARD_DRO_COROLLARY_UNLESS_STRENGTHENED`.

## Sources retained and storage

Reviewed PDFs and extracted text are under
the associated literature archive (retained outside this portable repository).
The primary mathematical concentration reference to include in any expanded
bibliography is Weissman, Ordentlich, Seroussi, Verdu & Weinberger,
“Inequalities for the L1 Deviation of the Empirical Distribution,” IEEE
Transactions on Information Theory 49(7), 2003. Its finite-alphabet bound is
the only additional ingredient needed for Candidate D; no source located in
the seven requested works is needed for the ball-inclusion/oracle argument.
