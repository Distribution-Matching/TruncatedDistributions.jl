# Moment matching

Given target moments ``(\tilde\mu, \tilde\Sigma)`` and box bounds ``[a, b]``,
find an underlying ``(\mu, \Sigma)`` whose box-truncation to ``[a, b]``
reproduces the targets.

```julia
using TruncatedDistributions

μ̃ = [0.12, -0.12]
Σ̃ = [0.41 0.05; 0.05 0.41]
a = [-1.0, -1.5]
b = [ 1.5,  1.0]

d = fit(TruncatedMvNormal, μ̃, Σ̃, a, b)   # the fitted distribution
mean(d), cov(d)                          # ≈ (μ̃, Σ̃)

# Same fit, returning the parameters and diagnostics:
μ_fit, Σ_fit, info = fit_mvnormal(μ̃, Σ̃, a, b)
@show info.method   # :lbfgs at this size; :bcd for n ≥ 9
@show info.loss     # the loss below, on the standardised problem
@show info.time
```

The loss is the averaged Frobenius loss
``L = \tfrac12 \cdot \tfrac1n \|\mu_A - \tilde\mu\|^2 + \gamma \cdot \tfrac12 \cdot \tfrac1{n^2} \|\Sigma_A - \tilde\Sigma\|_F^2``:
half the mean squared mean-residual entry plus ``\gamma`` times half the
mean squared covariance-residual entry. The weight ``\gamma`` (keyword
`gamma`, default ``1``) is exactly the per-entry weight of the
covariance relative to the mean, in every dimension: the default
``\gamma = 1`` weights them equally, and ``\gamma = 0.2`` would weight
the mean five times as heavily. ``L <`` `ftarget` bounds the RMS mean error by
``\sqrt{2\,\mathrm{ftarget}}`` and the RMS covariance error by
``\sqrt{2\,\mathrm{ftarget}/\gamma}``. See
[`set_loss_gamma!`](@ref).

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
problem. [`standardise`](@ref), [`standardise_params`](@ref) and
[`unstandardise_params`](@ref) expose the same change of variables, for
example to score a candidate `(μ, Σ)` by the loss the fit uses.

For a reproducible fit under the randomised (`:mvnormalcdf`) base case,
pass a `seed`.

## Two algorithms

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

Force a particular method:

```julia
fit_mvnormal(μ̃, Σ̃, a, b; method = :lbfgs)
fit_mvnormal(μ̃, Σ̃, a, b; method = :bcd)
fit_mvnormal(μ̃, Σ̃, a, b; method = :auto)   # default — picks by dimension
```

## Useful keyword arguments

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

The `:bcd` path additionally takes `bcd_selection` (`:softmax` default),
`bcd_accept_by` (`:marginal` default, or `:full` for monotone descent at
small `n`), and `bcd_polish` (default `false`).

## Targets that cannot be matched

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

## Lower-level building blocks

```julia
warm_start_diagonal(μ̃, Σ̃, a, b)   # per-axis univariate warm start; may throw InfeasibleMomentsError
block_coord_descent(μ̃, Σ̃, a, b)   # underlying BCD (experimental); returns (μ, Σ, hist, picks)
moment_loss(d, μ̃, Σ̃)              # scalar loss read off the cached moments
standardise(μ̃, Σ̃, a, b)           # (s, μ̃ᶻ = 0, R̃, aᶻ, bᶻ): the problem the fits solve
standardise_params(s, μ, Σ)       # map (μ, Σ) to the standardised coordinates; unstandardise_params inverts
```

## Truncated multivariate t

For the Student-t with fixed degrees of freedom `ν`, [`fit_mvt`](@ref)
solves the same problem for the location `μ` and scale matrix `Σ`:

```julia
d = fit(TruncatedMvT, 5.0, μ̃, Σ̃, a, b)
μ_fit, Σ_fit, info = fit_mvt(5.0, μ̃, Σ̃, a, b)   # with diagnostics
```

It runs warm-started joint LBFGS ([`warm_start_diagonal_t`](@ref) for the
start) on the closed-form gradient, with the same input checks, fallbacks
and warnings as `fit_mvnormal`. The gradient is assembled from the
truncated ``t_\nu`` moments of order ``\le 2`` and the truncated
``t_{\nu+2}(\mu, \nu\Sigma/(\nu+2))`` moments of order ``\le 4``, both
from one recursion tree. It takes the keywords `gamma`, `ftarget`, `seed`,
`iterations`, `time_limit`, `μ_init`, `Σ_init` and `verbose` with the same
meaning as for `fit_mvnormal`. On a box unbounded in some coordinate,
``\nu > 2`` is required. For the Gaussian the matching equations are the
maximum-likelihood equations of an exponential family; for the t they are
not, and `fit_mvt` is a method-of-moments solver in its own right.

See Carrizo Molina and Nazarathy, *Moment Matching of Box-Truncated
Elliptical Distributions, with Efficient Implementation for the
Multivariate Normal and Student-t* (in preparation), for
the derivation of the algorithms.
