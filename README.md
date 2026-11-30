# TruncatedDistributions.jl

[![CI](https://github.com/Distribution-Matching/TruncatedDistributions.jl/actions/workflows/CI.yml/badge.svg)](https://github.com/Distribution-Matching/TruncatedDistributions.jl/actions/workflows/CI.yml)
[![Docs](https://img.shields.io/badge/docs-stable-blue.svg)](https://Distribution-Matching.github.io/TruncatedDistributions.jl/stable/)
[![Docs (dev)](https://img.shields.io/badge/docs-dev-blue.svg)](https://Distribution-Matching.github.io/TruncatedDistributions.jl/dev/)

A Julia package for truncated distributions, providing functionality beyond
what is in [Distributions.jl](https://github.com/JuliaStats/Distributions.jl)
(whose `truncated` already covers basic univariate truncation).

Its main functionality is the **box-truncated multivariate normal** and,
since 0.5.0, the **box-truncated multivariate Student-t**: distribution
objects that expose the usual `mean`, `cov`, `pdf`, `rand`,
plus arbitrary raw moments via the recursive moment formula of
[Kan and Robotti (2017)](https://doi.org/10.1080/10618600.2017.1322092)
(and its Student-t analogue, after
[Galarza et al. (2021)](https://doi.org/10.1007/s00184-020-00802-1)),
run with recursion states shared between the faces of the box.
On top of that sits an optional moment-matching parameter-fitting layer.
The type hierarchy (`TruncatedMvDistribution{D, R, S}`) is generic in the
underlying distribution `D`, the truncation region `R`, and the cached
state `S`, so the package is designed to grow to other multivariate
families and other region types.

The package also ships specialized **univariate tools** (see below) — currently
a dynamic, ODE-based moment matcher — addressing problems that
`Distributions.truncated` does not.

## Features

- Box-truncated multivariate normal as a first-class distribution object —
  `mean`, `cov`, `pdf`, `rand`, `length`, `size`, `insupport`, truncation
  probability `tp(d)`, and arbitrary raw moments `raw_moment(d, κ)` via
  the recursion of Kan and Robotti (2017).
- ±Inf entries in the box bounds are handled natively (half-infinite and
  doubly-infinite faces both work).
- Lazy, cached, mutable state. Moments are computed on demand and stored;
  later queries reuse the cache, governed by a tolerance argument
  (`worst_tol`). The state of an existing distribution can be refreshed
  in place with new `(μ, Σ)` via `update_distribution!` — used to keep
  the recursion's state graph across inner-loop optimiser iterations.
- Two interchangeable backends for the base case of the recursion:
  `:mvnormalcdf` (default; Genz and Bretz separation-of-variables + QMC,
  much faster, Float64-only) and `:hcubature` (deterministic, works with
  any element type; used automatically for non-Float64 parameters). The randomised `:mvnormalcdf` base case is seedable
  (`set_kr_base_rng!`, or the `seed` keyword of `fit_mvnormal`) for a
  fully reproducible pipeline.
- Monte-Carlo moments for high dimension: `mc_moments(d)` and an automatic
  `tp` / `mean` / `cov` fallback above `n = 6` (`set_moment_mc!`), where
  the recursion tree is infeasible to build. Fast even at `n = 20` via
  `BasicBoxTruncatedMvNormal`.
- Optional moment-matching layer: `fit(TruncatedMvNormal, μ̃, Σ̃, a, b)`
  (or `fit_mvnormal(μ̃, Σ̃, a, b)`, which also returns diagnostics) recovers
  `(μ, Σ)` whose box-truncation has the requested moments, under a
  single per-entry covariance weight `γ` in an averaged loss (`gamma`,
  default `1`, so the mean and covariance entries are weighted equally). Picks joint LBFGS on a
  closed-form gradient, warm-started by per-axis univariate fits from
  [DistributionsFactories.jl](https://github.com/Distribution-Matching/DistributionsFactories.jl),
  for small problems and an experimental block-coordinate solver for
  larger ones. Invalid targets are rejected, and fits that fall short of
  the loss target warn (see *Targets that cannot be matched*).
- Box-truncated multivariate Student-t, `TruncatedMvT(ν, μ, Σ, a, b)`,
  with raw moments from a Student-t analogue of the Kan–Robotti recursion
  and t box probabilities from Genz–Bretz QMC (via
  AdditionalDistributions.jl) or adaptive cubature.
- Moment matching for the truncated t with fixed `ν`:
  `fit_mvt(ν, μ̃, Σ̃, a, b)`, on a closed-form gradient.
- Univariate tools: a dynamic (ODE-based) moment-matcher for one-dimensional
  truncated distributions — `dynamic_fit_locationscale` and
  `dynamic_fit_exponential` — implementing Liquet and Nazarathy (2015).

## Installation

```julia
using Pkg
Pkg.add("TruncatedDistributions")
```

Julia 1.10 or newer.

## Quick start

### Build a distribution and read off its moments

```julia
using TruncatedDistributions

μ = [0.5, 0.5]
Σ = [1.0 1.2;        # plain Matrix — auto-wrapped in a PDMat for you
     1.2 2.0]
a = [-1.0, -Inf]     # ±Inf box faces are fine
b = [ 0.5,  1.0]

d = TruncatedMvNormal(μ, Σ, a, b)   # alias for RecursiveMomentsBoxTruncatedMvNormal

length(d)             # 2
size(d)               # (2,)
insupport(d, [0, 0])  # true
tp(d)                 # probability mass inside the box (under the untruncated MvNormal)
mean(d)               # truncated mean
cov(d)                # truncated covariance
var(d); std(d); cor(d)
pdf(d, [0.0, 0.0])
logpdf(d, [0.0, 0.0])
rand(d)               # one sample via rejection from the untruncated MvNormal
rand(d, 100)          # 2 × 100 batch
```

`TruncatedMvNormal` is the recommended type up to moderate dimension. It
is an alias for `RecursiveMomentsBoxTruncatedMvNormal` — the longer name
spells out what the cached state holds. Its constructor builds the
recursion's state graph, whose states are shared between faces and
whose size still grows quickly with `n`, so it is practical up to about
`n = 8`. For high dimension use `BasicBoxTruncatedMvNormal`, a
no-recursion type that stores only `(μ, Σ)`: it integrates moments by
direct cubature at small `n` and by Monte Carlo above `n = 6` (see
`mc_moments` / `set_moment_mc!`), so `mean(d)` / `cov(d)` remain
cheap at `n = 20`.

Both `Σ` and the box bounds can be supplied as plain `Vector` / `Matrix`;
they will be wrapped in `PDMat` and converted internally.

### Access the untruncated distribution

The underlying `MvNormal` lives on `d.untruncated`, and the truncation
region on `d.region`:

```julia
d.untruncated      # the MvNormal(μ, Σ)
d.untruncated.μ
d.untruncated.Σ    # a PDMat
d.region           # the BoxTruncationRegion
d.region.a; d.region.b
pdf(d.untruncated, [0.0, 0.0])   # untruncated density
rand(d.untruncated, 100)         # untruncated samples
```

The first call to `mean(d)` / `cov(d)` runs the recursive moment formula
of Kan and Robotti (2017) and caches the result; repeated calls reuse the
cache. Above `n = 6` (configurable via `set_moment_mc!`) these instead
fall back to Monte-Carlo estimation, where the recursion is infeasible to
build — `mc_moments(d)` returns the `(tp, μ, Σ)` estimate directly.

### Tolerance and the cache

Each query carries a `worst_tol` keyword (default `1e-3`). If the cached
estimate's error bound is below this, the cached value is returned;
otherwise the package re-integrates. Tighten the tolerance to force a
higher-accuracy recompute:

```julia
mean(d; worst_tol = 1e-9)
```

### Arbitrary raw moments

`raw_moment(d, κ)` returns the unnormalised moment integral

```
∫_{[a,b]} x_1^{κ_1} … x_n^{κ_n}  φ(x; μ, Σ)  dx
```

for any multi-index `κ`. Divide by `raw_moment(d, zeros(Int, n))` to get
the corresponding truncated-distribution moment.

```julia
d  = TruncatedMvNormal(μ, Σ, a, b; max_moment_levels = 4)
m0 = raw_moment(d, [0, 0])              # = tp(d) up to integration error
m4 = raw_moment(d, [2, 2])              # truncated E[x₁² x₂²] · tp(d)
```

`max_moment_levels` (default `2`, set higher when you need them) controls
which orders are pre-allocated in the cache.

### Refresh an existing distribution in place

For inner-loop optimisation it is worth reusing the recursion-tree state
across `(μ, Σ)` updates rather than allocating a fresh tree each time:

```julia
update_distribution!(d.state, new_μ, new_Σ)   # rewrite (μ, Σ) in place
d_new = outer_dist_from_state(d.state)        # cheap wrapper around the refreshed state
mean(d_new)                                    # recomputed; cache was invalidated
```

This matters a lot at `n ≥ 5`: constructing the tree alone takes hundreds
of milliseconds and hundreds of megabytes at `n = 6`.

### Choosing the base-case backend

Two backends bottom out the recursion at the multivariate-normal box CDF:

```julia
set_kr_base_backend!(:mvnormalcdf)   # default; Genz–Bretz QMC; much faster
set_kr_base_backend!(:hcubature)     # deterministic; type-flexible (Dual numbers, BigFloat, …)
```

`:mvnormalcdf` is Float64-only. When the parameters carry another element
type, for example when you differentiate through the distribution via
ForwardDiff, the base case falls back to `:hcubature` automatically.
Select `:hcubature` explicitly when you want a deterministic base case.

## Moment-matching: `fit`

Given target moments `(μ̃, Σ̃)`, find `(μ, Σ)` whose box-truncation to
`[a, b]` reproduces them. `fit` returns the fitted distribution:

```julia
μ̃ = [0.12, -0.12]
Σ̃ = [0.41 0.05; 0.05 0.41]
a = [-1.0, -1.5]
b = [ 1.5,  1.0]

d = fit(TruncatedMvNormal, μ̃, Σ̃, a, b)
mean(d), cov(d)     # ≈ (μ̃, Σ̃)
params(d)           # (μ, Σ, a, b)
```

`fit_mvnormal` takes the same arguments and keywords and returns the
parameters together with the fitting diagnostics:

```julia
μ_fit, Σ_fit, info = fit_mvnormal(μ̃, Σ̃, a, b)
@show info.method   # :lbfgs at this size; :bcd for n ≥ 9
@show info.loss     # the loss below, on the standardised problem
@show info.time
```

The loss is the averaged Frobenius loss
`L = ½·(1/n)‖μA − μ̃‖² + γ·½·(1/n²)‖ΣA − Σ̃‖²_F`: half the mean squared
mean-residual entry plus `γ` times half the mean squared
covariance-residual entry. The weight `γ` (keyword `gamma`, default `1`)
is therefore exactly the per-entry weight of the covariance relative to
the mean, in every dimension: the default `γ = 1` weights them equally,
and `γ = 0.2` would weight the mean five times as heavily. `L < ftarget`
bounds the RMS mean error by `√(2·ftarget)` and the RMS covariance error
by `√(2·ftarget/γ)`.

**Standardisation.** The fits first standardise the problem. With `σ̃` the
target standard deviations, the change of variables `z = (x − μ̃) ./ σ̃`
maps the box to a box and the target to `(0, R̃)`, with `R̃` the target
correlation matrix. The fit solves that problem and maps the fitted
`(μ, Σ)` back, so the result is in the original coordinates. The solution
does not depend on this, but the loss does: `info.loss` and `ftarget` refer
to the standardised problem, whose residuals are in units of target standard
deviations (mean), relative errors of the target variances (diagonal of the
covariance) and errors on the correlation scale (off-diagonal). With
`γ = 1` the default `ftarget = 1e-4` therefore means a root-mean-square
error of at most about 1.4% of a standard deviation in the mean and about
0.014 on the correlation scale in the covariance, whatever the units of the
problem. [`standardise`], [`standardise_params`] and
[`unstandardise_params`] expose the same change of variables, for
example to score a candidate `(μ, Σ)` by the loss the fit uses.

Force a particular method:

```julia
fit_mvnormal(μ̃, Σ̃, a, b; method = :lbfgs)   # joint LBFGS + warm-start
fit_mvnormal(μ̃, Σ̃, a, b; method = :bcd)     # hybrid block coordinate descent (experimental)
fit_mvnormal(μ̃, Σ̃, a, b; method = :auto)    # default (dimension-based)
```

Useful keyword arguments:

| Keyword | Default | What it does |
| --- | --- | --- |
| `method` | `:auto` | `:auto`, `:lbfgs`, or `:bcd` |
| `n_threshold` | `8` | dimension cutoff used by `:auto` |
| `gamma` | `1` | per-entry covariance weight in the loss (`γ = 1` weights mean and covariance equally) |
| `ftarget` | `1e-4` | stop when loss drops below this (RMS errors ≤ `√(2·ftarget)`, covariance `÷ √γ`) |
| `seed` | `nothing` | seed the randomised base case for a reproducible fit |
| `iterations` | `50` / `30` | outer-iteration cap (LBFGS / BCD) |
| `time_limit` | `60.0` | seconds (LBFGS only) |
| `μ_init`, `Σ_init` | warm-start | override starting point |
| `verbose` | `false` | print one line per iteration |

The `:bcd` path also takes `bcd_selection` (`:softmax` default),
`bcd_accept_by` (`:marginal` default; `:full` for monotone descent at
small `n`), and `bcd_polish` (default `false`; a joint-LBFGS polish from
the BCD endpoint).

### Targets that cannot be matched

Not every target `(μ̃, Σ̃)` is the truncated mean and covariance of some
normal (or Student-t) law on the box, and no general criterion is known that
decides this in advance. The fit therefore checks what it can and otherwise
fails in a predictable way:

1. **Inputs incompatible with the box** throw an `ArgumentError`: a mean
   with some `μ̃ᵢ` outside `(aᵢ, bᵢ)`, a `Σ̃` that is not symmetric positive
   definite, non-finite entries, `aᵢ ≥ bᵢ`, mismatched dimensions, and for
   the t `ν ≤ 0`, or `ν ≤ 2` on an unbounded box. A user-supplied start
   (`μ_init`, `Σ_init`) at which the box carries numerically no mass is
   rejected too.
2. **An axis with no univariate fit.** The warm start solves each axis by
   `DistributionsFactories.truncated_locscale_params`, which throws
   `InfeasibleMomentsError` (re-exported) when no univariate law on
   `[aᵢ, bᵢ]` has mean `μ̃ᵢ` and variance `Σ̃ᵢᵢ`. The fit catches it, warns,
   and starts from the naive point `(μ̃, Σ̃)` instead. This suggests, but
   does not prove, that the target is unattainable.
3. **Loss target not reached.** If L-BFGS ends above `ftarget` (a positive
   minimum, a local minimum, or an iteration or time cap), the fit warns
   once and returns its best point; `info.loss` gives the final loss.
4. **Unattainable but within tolerance.** When no minimiser exists the loss
   can still fall below `ftarget` along a path on which `(μ, Σ)` drift away
   (entries growing, or `Σ` approaching singular). No warning is issued; the
   returned parameters move further out as `ftarget` is lowered.
5. **Numerical breakdown.** Trial points at which the box carries
   numerically no mass, or where a linear-algebra step fails, are given a
   large finite penalty loss with zero gradient, so the line search backs
   off. The returned law always has finite moments.

### Why two algorithms

> **Experimental.** The `:bcd` method (hybrid block coordinate descent,
> `block_coord_descent`) is experimental: it returns approximate fits whose
> reported loss at large `n` is a marginal-loss proxy, its interface may
> change, and it is not part of the companion paper. The `:auto` default
> still dispatches to it above `n_threshold = 8`.

| Regime | Cost driver | Recommended method |
| --- | --- | --- |
| `n ≤ 8` | one full-`n` moment recursion is fast (seconds at `n = 8`) | `:lbfgs` (joint warm-start + LBFGS on the analytic gradient) |
| `n ≥ 9` | the recursion's cost keeps growing with `n` | `:bcd` (experimental; block updates on size-1 / 2 / 3 marginals) |

The block coordinate descent works on 2-D and 3-D *marginals* of the
truncated normal, choosing the block that has the largest per-target
residual. This keeps the per-iteration cost flat in `n` while still
correcting joint correlation structure.

### Lower-level fitting API

```julia
warm_start_diagonal(μ̃, Σ̃, a, b)   # per-axis univariate warm start; may throw InfeasibleMomentsError
block_coord_descent(μ̃, Σ̃, a, b)   # underlying BCD (experimental); returns (μ, Σ, hist, picks)
moment_loss(d, μ̃, Σ̃)              # γ-weighted scalar loss off the cached moments
standardise(μ̃, Σ̃, a, b)           # (s, μ̃ᶻ = 0, R̃, aᶻ, bᶻ): the problem the fits solve
standardise_params(s, μ, Σ)       # map (μ, Σ) to the standardised coordinates; unstandardise_params inverts
set_loss_gamma!(1.0)              # set the covariance weight γ globally
```

## Box-truncated multivariate t

The Student-t with fixed degrees of freedom `ν`, location `μ` and scale
matrix `Σ` (not the covariance) is available on the same footing:

```julia
ν = 5.0
d = TruncatedMvT(ν, [0.0, 0.0], [1.0 0.3; 0.3 1.0], [-1.0, -1.5], [1.5, Inf];
                 max_moment_levels = 2)
mean(d); cov(d); tp(d)
raw_moment(d, [1, 1])
```

Raw moments come from a Student-t analogue of the Kan–Robotti recursion:
each node uses a *helper* law with `ν − 2` degrees of freedom and face
conditionals with `ν − 1`, so the recursion closes within the t family.
On a box that is unbounded in some coordinate, a moment of order `L`
needs `ν > L`. Under the `:mvnormalcdf` backend the t box probabilities
come from the Genz–Bretz QMC routine of
[AdditionalDistributions.jl](https://github.com/Santymax98/AdditionalDistributions.jl)
(set the sample count with `set_kr_t_qmc_samples!`, default `40_000`);
under `:hcubature` they use adaptive cubature.

Moment matching for the truncated t:

```julia
μ̃ = [0.10, -0.10]
Σ̃ = [0.40 0.05; 0.05 0.40]
d = fit(TruncatedMvT, 5.0, μ̃, Σ̃, [-1.0, -1.5], [1.5, Inf])
μ_fit, Σ_fit, info = fit_mvt(5.0, μ̃, Σ̃, [-1.0, -1.5], [1.5, Inf])   # with diagnostics
```

`fit_mvt` runs warm-started joint LBFGS on the closed-form gradient of the
same loss as `fit_mvnormal`. The gradient needs the truncated `t_ν`
moments of order ≤ 2 and the truncated `t_{ν+2}(μ, νΣ/(ν+2))` moments of
order ≤ 4; both come from a single recursion tree. Unlike the Gaussian
case, the moment-matching equations for the t are not maximum-likelihood
equations. On an unbounded box `ν > 2` is required.

## Univariate tools: dynamic moment matching

Separate from the multivariate machinery, the package provides a univariate
**dynamic moment-matching** tool, implementing Liquet and Nazarathy (2015). To
match the moments of a distribution truncated to `[a, b]`, it follows a homotopy:
starting from the (explicit) untruncated solution, it integrates an ODE for the
parameters that holds the target moments fixed while the truncation interval
shrinks down to `[a, b]`. One solve yields the answer *and* the whole trajectory
of solutions for every intermediate interval.

```julia
# Location-scale family (any symmetric kernel; default Normal).
# Find (location, scale) whose truncation to [-0.9, 1.35] has mean 0.1, sd 0.6:
r = dynamic_fit_locationscale(0.1, 0.6, -0.9, 1.35)
solution(r)            # ≈ [-0.20604, 1.12262]

# Any symmetric kernel works (default Normal). Laplace, Logistic, Student-t, …:
using Distributions
r = dynamic_fit_locationscale(0.2, 1.0, -1.0, 3.0; kernel = Laplace())
r = dynamic_fit_locationscale(0.2, 1.0, -1.0, 3.0; kernel = TDist(5), epsilon = 1e-3)

# Exponential family on [0, b] — a non location-scale family, so a separate path.
# Find the rate whose truncation to [0, 5] has mean 2.4 (feasible since mean < b/2):
r = dynamic_fit_exponential(2.4, 5.0)
solution(r)            # ≈ [0.048046]
```

Light-tailed kernels (Normal, Laplace, Logistic) recover to ~1e-9; heavier tails
(Student-t with small degrees of freedom) need a smaller `epsilon`.

Both reproduce the worked examples (Figs. 1–2) of the paper. Pass `save_z` to
record the parameter trajectory for plotting. The integration is a built-in
fixed-step RK4 (no external ODE-solver dependency); see the docs for details,
including a note on a typo in the paper's printed coefficients that this code
corrects.

## Bundled examples

A small library of pre-defined cases for testing and benchmarking:

```julia
get_example_sizes()                 # which n are available
get_num_examples(2)                 # how many at that n
ne = get_example(n = 2, index = 4)  # the example as a NormalExample
d  = dist_from_example(ne)          # built as a RecursiveMomentsBoxTruncatedMvNormal
```

The library includes standard examples from the literature:

| Example | Source |
| --- | --- |
| 2.3, 3.4, 5.4 | Examples 1, 2, 3 of Manjunath and Wilhelm (2021) |
| 2.5 | running example of Wilhelm and Manjunath (2010), `tmvtnorm` |
| 3.3, 5.3, 8.3 | Φ₃ᵉˣ, Φ₅ᵉˣ, Φ₈ᵉˣ of Genz and Bretz (2009), §1.3 |
| 3.5 | running example of the R package `MomTrunc` |

## Tests

```julia
] test
```

The unit suite covers regions, the 1D moment recurrence, the multivariate
recursion cross-checked against direct cubature, gradient correctness
(including the γ weighting), Monte-Carlo moments against the recursion,
seeded reproducibility, the `fit_mvnormal` end-to-end recovery, the
truncated-t recursion against cubature, the truncated-t gradient against
finite differences, `fit_mvt` parameter recovery, and the behaviour of
the fit on invalid, infeasible and unattainable targets.

Long-running benchmark scripts for the companion paper live in a
separate repository:
<https://github.com/Distribution-Matching/numerical-examples-for-moment-matching-of-truncated-multivariate-normals>.

## References

- Kan, R. and Robotti, C. (2017). "On Moments of Folded and Truncated
  Multivariate Normal Distributions." *Journal of Computational and
  Graphical Statistics*, 26(4), 930–934.
  https://doi.org/10.1080/10618600.2017.1322092
- Genz, A. and Bretz, F. (2009). *Computation of Multivariate Normal and
  t Probabilities*. Lecture Notes in Statistics 195, Springer. (Algorithm
  used by the default `:mvnormalcdf` backend.)
- Genz, A. and Bretz, F. (2002). "Comparison of methods for the
  computation of multivariate t probabilities." *Journal of Computational
  and Graphical Statistics*, 11(4), 950–971. (Algorithm behind the t box
  probabilities.)
- Galarza, C. E., Lin, T.-I., Wang, W.-L. and Lachos, V. H. (2021). "On
  moments of folded and truncated multivariate Student-t distributions
  based on recurrence relations." *Metrika*, 84(7), 825–850.
  https://doi.org/10.1007/s00184-020-00802-1
- Manjunath, B. G. and Wilhelm, S. (2021). "Moments calculation for the
  doubly truncated multivariate normal density." *Journal of Behavioral
  Data Science*, 1(1), 17–33. https://doi.org/10.35566/jbds/v1n1/p2
- Wilhelm, S. and Manjunath, B. G. (2010). "tmvtnorm: A package for the
  truncated multivariate normal distribution." *The R Journal*, 2(1),
  25–29.
- The fitting algorithms and the truncated-t gradient are described in the
  companion paper *Moment Matching of Box-Truncated Elliptical Distributions, with
  Efficient Implementation for the Multivariate Normal and Student-t* (Carrizo Molina & Nazarathy).
- Liquet, B. and Nazarathy, Y. (2015). "A dynamic view to moment matching of
  truncated distributions." *Statistics & Probability Letters*, 104, 87–93.
  https://doi.org/10.1016/j.spl.2015.05.006 (the univariate dynamic
  moment-matching tool).
