# Changelog

All notable changes to this project are documented here. The format is based on
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project
follows [Julia-style semantic versioning](https://pkgdocs.julialang.org/v1/compatibility/)
(for `0.x` releases, a bump of the minor version may include breaking changes).

## [Unreleased]

## [0.7.0] — 2026-11-30

Versions 0.4.0 to 0.6.0 were not registered, so 0.7.0 is the first
registered release since 0.3.0 and includes their changes, listed below.

### Added

- **Standardised fits** (issue #7). `fit_mvnormal`, `fit_mvt` and `fit`
  first standardise the problem by the change of variables
  `z = (x − μ̃) ./ σ̃` (`σ̃` the target standard deviations), which maps the
  box to a box and the target to `(0, R̃)` with `R̃` the target correlation
  matrix, solve it, and map the fitted `(μ, Σ)` back. The returned
  parameters are equivariant under shifts and rescalings of the axes.
  **Breaking:** the loss, `info.loss` and `ftarget` now refer to the
  standardised problem, so a loss value means the same in any units (with
  `γ = 1`, `ftarget = 1e-4` is an RMS error of about 1.4% of a standard
  deviation in the mean and about 0.014 on the correlation scale). Fits
  of targets far from unit scale, previously dominated by their
  largest-scale entries, are affected most; minimisers are unchanged.
  `info` gains a `standardisation` field.
- **Notation follows the paper.** Targets are written `μ̃`, `Σ̃` (tildes,
  as in the paper) instead of `μ̂`, `Σ̂` throughout the code and docs.
  **Breaking:** the fields of the bundled examples are renamed
  `NormalExample.μ̂`, `.Σ̂` → `.μ̃`, `.Σ̃`.
- **`Standardisation`, `standardise`, `standardise_box`,
  `standardise_params`, `unstandardise_params`** expose the change of
  variables, for example to score a candidate `(μ, Σ)` by the loss the
  fits use.
- **`fit(TruncatedMvNormal, μ̃, Σ̃, a, b)` and `fit(TruncatedMvT, ν, μ̃, Σ̃, a, b)`**
  return the fitted distribution; `fit_mvnormal` and `fit_mvt` still
  return `(μ, Σ, info)` with diagnostics.
- **Robust fitting.** Targets that no law on the box can have (a mean
  outside the box, non-finite entries, a covariance that is not symmetric
  positive definite) throw an `ArgumentError`, as does a user start at
  which the box carries numerically no mass. If the warm start finds no
  univariate solution on some axis, or puts no mass on the box, the fit
  warns and starts from the naive point `(μ̃, Σ̃)`. `fit_mvnormal`,
  `fit_mvt` and `fit` warn once when the loss target is not reached.
  Linear-algebra failures and non-finite moments inside a loss or gradient
  evaluation return a large finite penalty with zero gradient, so the line
  search backs off.
- `InfeasibleMomentsError` (from DistributionsFactories.jl) is re-exported.
- **Literature examples** in the bundled library: 2.5 (Wilhelm and
  Manjunath 2010), 3.4 and 5.4 (Manjunath and Wilhelm 2021, Examples 2
  and 3), 3.5 (the `MomTrunc` documentation example), alongside 2.3
  (Manjunath and Wilhelm 2021, Example 1) and the Genz–Bretz examples 3.3,
  5.3 and 8.3.

### Changed

- **Warm start via DistributionsFactories.jl 0.2.** `warm_start_diagonal`
  and `warm_start_diagonal_t` solve each axis by
  `truncated_locscale_params` (damped Newton on closed-form truncated
  moments, about 1 µs per axis for the normal and 5 µs for the t) instead
  of 1-D L-BFGS (normal) and Nelder–Mead on the recursion (t). The target
  correlations are kept. This fixes the normal warm start silently
  returning the naive start on semi-infinite axes. Infeasible axes throw
  `InfeasibleMomentsError`.
- **Default base case is `:mvnormalcdf`** (quasi-Monte-Carlo), falling
  back to `:hcubature` for non-`Float64` parameters.
- **Faster recursion on semi-infinite boxes.** Face terms whose weight is
  zero (an infinite bound) are skipped, so their sub-recursions are not
  evaluated; results are unchanged. For example 3.3 the normal recursion
  drops from 16 to 7 states and the `t_7` one from 39 to 15.
- **Default `gamma` is now `1`** (was `0.2`) for `fit_mvnormal`, `fit_mvt`
  and the global `set_loss_gamma!` setting, so mean and covariance entries
  are weighted equally by default, matching the benchmarks of the paper.
  The minimisers (zero set) are unchanged, but default loss values,
  `info.loss` and optimiser paths differ. Pass `gamma = 0.2` to recover the
  old behaviour.
- **Log-Cholesky parameterisation (breaking).** The packed parameter vector
  is now `(μ, V)` with `V_kk = log U_kk` and `V_kl = U_kl` for `k < l`, where
  `UᵀU = Σ⁻¹`, so every real vector is valid and iterates cannot cross
  `det U = 0`. Applies to `vector_moment_loss`, `vector_moment_loss_t`,
  `vector_fg_true_loss`, `vector_fg_true_loss!`, `vector_fg_true_loss_t`,
  `vector_grad_true_loss`, `make_param_vec_from_μ_Σ`, `make_param_vec_from_μ_U`
  and `make_μ_Σ_from_param_vec`; `grad_true_loss` and `grad_true_loss_t` return
  `(g_μ, g_V)`; `moment_grad_U` is renamed `moment_grad_V`. Line-search trial
  points with `|V_kk| > 20` return a large finite penalty.

### Fixed

- **Dynamic moment matching** (`dynamic_fit_locationscale`,
  `dynamic_fit_exponential`, added in 0.3.0):
  - The homotopy started at a fixed distance `(1 − ε)/ε` in the units of
    `x`, so problems on a large scale returned wrong parameters with no
    error (an exponential with mean 480 on `[0, 1000]` was 8× off). The
    start now moves further out with the problem's scale (100 standard
    deviations, or 100 means).
  - `dynamic_fit_exponential` was inaccurate as the mean approaches `b/2`
    and the rate 0, from cancellation in `B₁₁` and from the integration's
    absolute error. It now uses a series for small `rate·b` and polishes
    the endpoint by Newton's method on the exact equation.
  - `dynamic_fit_locationscale` validates `a < mean < b` and
    `std² ≤ (b − mean)(mean − a)`, rejects kernels without a finite
    variance, accounts for a kernel's own mean in the starting point, and
    warns when the fitted law misses the target (new keyword `rtol`).
  - `epsilon` must lie in `(0, 1)`, `nsteps` be at least 1, and `save_z`
    lie on the path; values saved at `save_z` now have the full RK4
    accuracy instead of that of the nearest grid point.
  - The docstring now matches the kernels the tests validate (Normal,
    Laplace, Logistic, and Student-t) and notes that heavy tails need a
    smaller `epsilon`.
- `fit_mvnormal` and `fit(TruncatedMvNormal, …)` threw for every
  one-dimensional problem (the box-mass check called `mvnormcdf`, which
  needs `n ≥ 2`).
- `fit_mvt` could report a loss below the target on an unattainable
  target: L-BFGS walks to huge scales, where the t recursion's moments
  lose accuracy. It now warns when the fitted scale matrix exceeds `1e3`
  on the standardised scale (fits of attainable targets stay below about
  10).
- `fit_mvt` throws an `ArgumentError` for a `Σ_init` that is not positive
  definite, as `fit_mvnormal` does.
- BCD with no block size in `1:n` returned the start with loss 0 and no
  warning; it now throws an `ArgumentError`. Its one-dimensional block
  updates use the γ-weighted loss they are accepted by.
- Negative seeds and `seed = typemax(Int)` with `method = :bcd` threw on
  Julia 1.10; seeds are now used modulo `2^64` (non-negative seeds give
  the same streams as before).
- **Docs deploy** uses `GITHUB_TOKEN` (deploy keys are disabled for the
  repository, so the SSH key was refused since June 2026).

## [0.6.0] — 2026-10-22

### Changed

- **Averaged Frobenius moment-matching loss (breaking).** The loss is now
  `L = ½·(1/n)‖μA − μ̂‖² + γ·½·(1/n²)‖ΣA − Σ̂‖²_F`, the mean squared
  mean-residual entry plus `γ` times the mean squared covariance-residual
  entry (halved), replacing `L = L1 + γ·r(n)·L2` with `r(n) = 2/(n+1)`.
  `r(n)` counted the `n(n+1)/2` distinct covariance entries while the
  Frobenius norm sums all `n²`, so the mean/covariance balance still
  drifted with `n`; now `γ` is exactly the per-entry covariance weight in
  every dimension, and `L < ftarget` bounds the RMS mean error by
  `√(2 ftarget)` and the RMS covariance error by `√(2 ftarget / γ)`. The
  minimisers (zero set) are unchanged, but loss values, `info.loss`,
  `ftarget` semantics and optimiser paths differ from 0.5.0. Applies to
  `moment_loss`, `moment_loss_t`, the closed-form gradients, `fit_mvnormal`
  and `fit_mvt`. The BCD block score no longer divides by `k(k+3)/2`,
  since the block loss is already an average.
- **Default `ftarget` is now `1e-4`** (was `1e-3`) for `fit_mvnormal`,
  `fit_mvt` and `block_coord_descent`. The averaged loss is smaller than
  the old one by a factor of about 2.5 at `n = 2` rising to about 14 at
  `n = 8`, so `1e-4` keeps roughly the old strictness; it bounds the RMS
  mean error by `0.014` and the RMS covariance error by `0.014/√γ`.

## [0.5.0] — 2026-10-15

### Added

- **Box-truncated multivariate Student-t.** `TruncatedMvT(ν, μ, Σ, a, b;
  max_moment_levels)` with `mean`, `cov`, `tp`, `raw_moment` and
  `raw_moment_dict`. Raw moments come from a Student-t analogue of the
  Kan–Robotti recursion: each node uses a helper law with `ν − 2` degrees
  of freedom (from `∇f_{ν−2} = −Σ_H⁻¹(x−μ) f_ν`) and Student-t face
  conditionals with `ν − 1`. Non-integer `ν` is supported. On a box
  unbounded in some coordinate, a moment of order `L` needs `ν > L`
  (checked at construction).
- **t box probabilities** via the Genz–Bretz QMC routine of
  AdditionalDistributions.jl under the `:mvnormalcdf` backend (dimension
  ≥ 3; 2-D boxes use cubature, which is faster and more accurate there),
  or adaptive cubature under `:hcubature`. `set_kr_t_qmc_samples!` sets the
  QMC sample count (default `40_000`).
- **Moment matching for the truncated t.** `fit_mvt(ν, μ̂, Σ̂, a, b)`:
  warm-started (`warm_start_diagonal_t`) joint LBFGS on the closed-form
  gradient of the γ-weighted loss, assembled from truncated `t_ν` moments
  of order ≤ 2 and truncated `t_{ν+2}(μ, νΣ/(ν+2))` moments of order ≤ 4.
  One recursion tree serves both (`t_moment_matching_pair`, `TMomentPair`).
  Lower-level: `moment_loss_t`, `vector_moment_loss_t`,
  `vector_fg_true_loss_t`, `grad_true_loss_t`.
- New dependency: AdditionalDistributions.jl (`0.3`).

### Changed

- **Much faster Kan–Robotti recursion at higher `n`.** Face states are now
  shared: the conditional law given a set of fixed faces does not depend
  on the order in which they were fixed, so the recursion is a DAG with
  `Σ_d C(n,d) 2^d` states instead of a tree with `Σ_d n!/(n-d)! 2^d`; and
  each state is expanded only to the order its parent reads (children at
  order `L - 1`, none at order 0), so the depth is `L + 1` rather than `n`.
  An order-4 gradient now costs 0.15 s at `n = 5`, 1.5 s at `n = 7` and
  14 s at `n = 10` (previously 0.46 s, 79 s, and days). The truncated-t
  recursion shares states the same way (keyed by faces and helper steps).
- `fit_mvnormal`'s `:auto` dispatch now uses joint LBFGS up to
  `n_threshold = 8` (was 6).
- The hybrid block coordinate descent (`method = :bcd`,
  `block_coord_descent`) is now marked **experimental** in the docs: it
  returns approximate fits and its interface may change. Behaviour is
  unchanged, and `:auto` still uses it for `n ≥ 7`.

## [0.4.0] — 2026-07-07

### Added

- **Monte-Carlo moments for high dimension.** `mc_moments(d)` returns
  `(tp, μ, Σ)` by rejection sampling (in-place, allocation-light), and
  `tp(d)` / `mean(d)` / `cov(d)` fall back to it automatically for
  dimension `n > 6` (configurable via `set_moment_mc!`), where adaptive
  cubature is exponential and the Kan–Robotti tree is infeasible even to
  build. Fast at high `n` (n = 20 in ~0.1 s). Use
  `BasicBoxTruncatedMvNormal` at high `n`: the recursive `TruncatedMvNormal`
  constructor eagerly builds the full `2^{n-1}(n-1)!` child tree and is
  unconstructable past `n ≈ 8`, whereas the Basic type stores only
  `(μ, Σ)` and computes moments purely by MC.
- **Single covariance weight `gamma` for the moment-matching loss.** The
  loss is now `L = L1 + gamma·r(n)·L2` with `r(n) = 2/(n+1)` the ratio of
  mean to covariance parameter counts. `gamma` is scale-free: `gamma = 1`
  balances the two residual blocks for every `n`, and the new default
  `gamma = 0.2` weights the mean 5× the covariance. Set globally with
  `set_loss_gamma!` / `get_loss_gamma`, or per fit via the `gamma` keyword
  of `fit_mvnormal`. **Breaking:** the loss (and hence `moment_loss`,
  `info.loss`, and the fit thresholds) is no longer the unweighted
  `L1 + L2`.
- **Reproducible fits.** The `:mvnormalcdf` base case defaulted to
  `RandomDevice()` and ignored `Random.seed!`. A settable base-case RNG
  (`set_kr_base_rng!` / `get_kr_base_rng`) plus a `seed` keyword on
  `fit_mvnormal` (which seeds both the base case and the BCD softmax
  stream) make a fit — and its accept/reject path — repeat run to run.
- `fit_mvnormal` BCD path: new keyword arguments `bcd_polish` (run a short
  joint LBFGS polish from the BCD endpoint when the full n-dim loss is
  still above `ftarget`; default `false`) and `bcd_polish_iterations`
  (default 10). This makes the final "polish" step of the paper's
  Algorithm 2 available through the public front door; `info` gains
  `polished` and `loss_before_polish` fields.

### Fixed

- **Deep-tail robustness of the moment recursion.** The univariate
  truncated-normal `moments` recurrence divided by a naively-computed
  cdf difference, which cancels to exactly 0 when both bounds sit far
  in a tail (e.g. a finite box face 20σ out) and sent `Inf`/`NaN` up
  the Kan–Robotti tree; it now divides by the truncation mass that
  Distributions.jl computes stably in log space. Additionally, a
  recursion state whose box probability underflows to zero (or is
  non-finite) now zero-fills its raw-moment cache instead of recursing
  into degenerate children.
- `fit_mvnormal` BCD path: the loss monitor now matches the acceptance
  gate. With `bcd_accept_by = :full` the full n-dim loss (already
  computed for acceptance) is also the stopping criterion and the
  reported `info.loss`; previously the marginal-sum proxy was always
  used, so full-acceptance runs never noticed reaching `ftarget` and
  ground on to the iteration cap.
- **`mean(d)`, `cov(d)` and `tp(d)` on `TruncatedMvNormal` now use the
  Kan–Robotti moment cache** instead of silently falling back to generic
  n-dimensional adaptive cubature. The fallback was exponentially slow in
  dimension (≈ 220 s for a first `mean(d)` at n = 5 versus ≈ 0.4 s via
  the recursion) and contradicted the documented behaviour. The state's
  `tp_err` / `μ_err` / `Σ_err` fields are set to the base-case
  integrator's characteristic error scale (1e-5 for `:mvnormalcdf` at
  m = 10^4; 1e-6 for `:hcubature`), not a certified per-moment bound.

## [0.3.0] — 2026-06-13

### Added

- **Univariate tools — dynamic (ODE-based) moment matching**, implementing
  Liquet & Nazarathy, *A dynamic view to moment matching of truncated
  distributions*, Stat. Probab. Lett. 104 (2015):
  - `dynamic_fit_locationscale(mean, std, a, b; kernel = Normal(), …)` for any
    symmetric location-scale family (validated for Normal, Laplace, Logistic,
    and Student-t kernels);
  - `dynamic_fit_exponential(mean, b; …)` for the exponential (a non
    location-scale family, on its own ODE path);
  - the `DynamicMomentMatch` result type (carrying the full parameter
    trajectory) and `solution`.

  Reproduces both worked examples from the paper, uses a dependency-free
  built-in RK4 integrator (via the `s = (1-z)/z` reparameterisation), and
  corrects a typo in the paper's printed coefficients (the explicit `pᵢ` list
  drops the integer factor `i` of the general Eq. (11)).
- `Statistics` `[compat]` entry, now that it is an independently-versioned
  standard library.

### Changed

- Migrated to **Optim 2** (built on DifferentiationInterface + ADTypes). New
  direct dependencies: `ADTypes`, `ForwardDiff`, `NLSolversBase`.
- Relaxed the `Parameters` `[compat]` to allow `0.13`.
- README and docs reframed: the package targets truncated distributions beyond
  what is in Distributions.jl, rather than being multivariate-only.

### Removed

- **Breaking:** dropped support for Optim 1.x (`[compat]` `Optim = "2"`). The
  Optim 2 autodiff API is incompatible with 1.x, which is the breaking change
  behind the `0.2.0 → 0.3.0` bump.

### Fixed

- Seeded the randomized-QMC (`:mvnormalcdf`) Kan–Robotti cross-check test and
  loosened its tolerance, removing an occasional CI flake.

## [0.2.0]

- Initial development releases: box-truncated multivariate normal distribution
  object, Kan–Robotti recursive moments with `:hcubature` and `:mvnormalcdf`
  backends, and the `fit_mvnormal` moment-matching layer (joint LBFGS +
  warm-start and hybrid block-coordinate descent).
