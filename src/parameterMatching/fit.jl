"""
    fit_mvnormal(μ̃, Σ̃, a, b; method = :auto, n_threshold = 8, ...)

Find a multivariate-normal `(μ, Σ)` whose box truncation to `[a, b]` has
mean `μ̃` and covariance `Σ̃`. Returns `(μ, Σ, info)`, where `info` is a
NamedTuple carrying the final loss, wall time, method actually used and
algorithm-specific traces.

# Notes

The fit first standardises the problem with [`standardise`](@ref): the
change of variables `z = (x − μ̃) ./ σ̃`, with `σ̃` the target standard
deviations, maps the box to a box and the target to `(0, R̃)`, with `R̃`
the target correlation matrix. It solves that problem and maps the
fitted `(μ, Σ)` back, so the returned parameters are in the original
coordinates and are equivariant under shifts and rescalings of the axes.
The loss, `info.loss` and `ftarget` all refer to the standardised
problem, so a loss value means the same whatever the units: its mean
residuals are in target standard deviations, and its covariance
residuals are relative variance errors (diagonal) and errors on the
correlation scale (off-diagonal). A user start `μ_init`, `Σ_init` is
given in the original coordinates.

The loss is the averaged Frobenius loss
`L = ½·(1/n)‖μA − μ̃‖² + γ·½·(1/n²)‖ΣA − Σ̃‖²_F` of the standardised
problem, so the covariance
weight `gamma` (default 1) is exactly the per-entry weight of the
covariance relative to the mean, in every dimension: `gamma = 1` weights
them equally, `gamma < 1` favours the mean (0.2 ⇒ mean 5× the
covariance), `gamma > 1` favours the covariance. `L < ftarget` bounds
the RMS mean error by `√(2 ftarget)` and the RMS covariance error by
`√(2 ftarget / gamma)`, on the standardised scale (so about 1.4% of a
standard deviation for the default `ftarget = 1e-4`). The warm start
fits each axis separately by
`DistributionsFactories.truncated_locscale_params` and keeps the target
correlations.

Invalid targets (a mean outside the box, a covariance that is not
symmetric positive definite, non-finite entries) throw an
`ArgumentError`. If an axis has no univariate fit, the fit warns and
starts from `(μ̃, Σ̃)`; if the loss ends above `ftarget`, it warns and
returns its best point.

For a reproducible fit under the (randomised-QMC) `:mvnormalcdf` base
case, pass `seed`: it installs a seeded `MersenneTwister` as the
base-case RNG for the duration of the call, so the box probabilities —
and the BCD accept/reject path built on them — repeat run to run.

# Methods

* `:auto`  — pick `:lbfgs` for `length(μ̃) ≤ n_threshold` and `:bcd` for
            larger problems. The default `n_threshold = 8` reflects the
            crossover where a single full-dimension Kan–Robotti gradient
            call starts to cost minutes.
* `:lbfgs` — joint LBFGS over the packed `(μ, V)` parameter vector (with
            `U U^T = Σ^{-1}`), warm-started by a coordinate-wise diagonal
            fit. Recommended for n ≤ 8.
* `:bcd`   — hybrid block coordinate descent over blocks of size 1, 2, 3.
            **Experimental**: approximate fits, interface may change.
            Used above `n_threshold`.

# Common keyword arguments

* `μ_init`, `Σ_init` — starting point for the optimiser. If omitted, the
                      coordinate warm-start is used, or the naive point
                      `(μ̃, Σ̃)`, with a warning, if some axis has no
                      univariate solution.
* `ftarget`         — stop when the loss falls below this (default 1e-4);
                      a warning is issued if the fit ends above it.
* `gamma`           — covariance-term weight (default 1); see Notes.
* `seed`            — if given, seed the base-case RNG for a reproducible
                      fit (default `nothing`, i.e. non-deterministic QMC).
* `time_limit`      — seconds (`:lbfgs` only; the BCD path is paced
                      instead by `iterations × bcd_inner_iters`).
* `iterations`      — outer-loop iteration cap (default 50 for LBFGS,
                      30 for BCD).
* `verbose`         — print one line per iteration.

# BCD-specific keyword arguments

* `bcd_block_sizes`, `bcd_inner_iters`, `bcd_accept_by`,
  `bcd_selection`, `bcd_softmax_T` — passed through to
  `block_coord_descent`.
* `bcd_polish` — run a short joint LBFGS polish from the BCD endpoint
  when the full n-dim loss is still above `ftarget` (default `false`;
  each polish iteration costs one full-dimension Kan–Robotti gradient
  call, affordable up to n ≈ 6).
* `bcd_polish_iterations` — iteration cap for the polish (default 10).

Note on `info.loss` for the BCD path: with `bcd_accept_by = :full` or
after a polish it is the full n-dim loss; with `bcd_accept_by =
:marginal` and no polish it is the BCD's marginal-loss monitor (sum of
block-marginal residuals), a proxy that never requires a
full-dimension call.

# Returns

`(μ, Σ, info)`. The `info` NamedTuple has at least

* `method`     - symbol actually used
* `loss`       - final loss `½(1/n)‖μA − μ̃‖² + γ·½(1/n²)‖ΣA − Σ̃‖²_F` of
                 the standardised problem
* `standardisation` - the [`Standardisation`](@ref) used; method traces
                 (`res`, `hist`, …) are in its coordinates
* `time`       - wall-clock seconds
* `iterations` - outer iterations consumed

Method-specific entries (`hist`, `picks`, …) are passed through unchanged.

# Example

```julia
using TruncatedDistributions

μ̃ = [0.12, -0.12]
Σ̃ = [0.41 0.05; 0.05 0.41]
a = [-1.0, -1.5]
b = [ 1.5,  1.0]

μ, Σ, info = fit_mvnormal(μ̃, Σ̃, a, b)
```
"""
function fit_mvnormal(μ̃::AbstractVector, Σ̃::AbstractMatrix,
                     a::AbstractVector, b::AbstractVector;
                     method::Symbol = :auto,
                     n_threshold::Int = 8,
                     μ_init::Union{Nothing, AbstractVector} = nothing,
                     Σ_init::Union{Nothing, AbstractMatrix} = nothing,
                     ftarget::Float64 = 1e-4,
                     time_limit::Float64 = 60.0,
                     iterations::Union{Nothing, Int} = nothing,
                     verbose::Bool = false,
                     bcd_block_sizes::Vector{Int} = [1, 2, 3],
                     bcd_inner_iters::Int = 10,
                     bcd_accept_by::Symbol = :marginal,
                     bcd_selection::Symbol = :softmax,
                     bcd_softmax_T::Float64 = 1.0,
                     bcd_polish::Bool = false,
                     bcd_polish_iterations::Int = 10,
                     gamma::Real = 1.0,
                     seed::Union{Nothing, Integer} = nothing)
    n = length(μ̃)
    size(Σ̃) == (n, n) ||
        throw(DimensionMismatch("Σ̃ must be $(n)×$(n); got $(size(Σ̃))"))
    length(a) == n == length(b) ||
        throw(DimensionMismatch("a, b must have length $(n)"))
    all(a .< b) ||
        throw(ArgumentError("each a[i] must be strictly less than b[i]"))
    _check_target(μ̃, Σ̃, a, b)

    chosen = method === :auto ? (n <= n_threshold ? :lbfgs : :bcd) : method
    chosen in (:lbfgs, :bcd) ||
        throw(ArgumentError("method must be :auto, :lbfgs, or :bcd; got $method"))

    # Solve the standardised problem (target (0, R̃) on the standardised
    # box) and map the solution back at the end; see `standardise`. A user
    # start is mapped to the standardised coordinates too.
    stdz, μ̃_v, Σ̃_m, a_v, b_v = standardise(μ̃, Σ̃, a, b)
    μ_init, Σ_init = standardise_params(stdz, μ_init, Σ_init)

    # Set the loss weight γ and (optionally) a seeded base-case RNG for the
    # duration of the fit, restoring the previous globals on exit so callers
    # are not surprised by lingering state.
    prev_gamma = set_loss_gamma!(gamma)
    prev_rng = seed === nothing ? nothing : set_kr_base_rng!(MersenneTwister(_seed_value(seed)))
    try
        # Warm-start unless caller supplied an initial point.
        from_ws = μ_init === nothing && Σ_init === nothing
        if μ_init === nothing || Σ_init === nothing
            μ_ws, Σ_ws = _warm_start_or_naive(
                () -> warm_start_diagonal(μ̃_v, Σ̃_m, a_v, b_v), μ̃_v, Σ̃_m)
            μ_init === nothing && (μ_init = μ_ws)
            Σ_init === nothing && (Σ_init = Σ_ws)
        end
        μ0 = collect(Float64, μ_init)
        Σ0 = Matrix{Float64}(Σ_init)
        if from_ws && !_has_mass(μ0, Σ0, a_v, b_v)
            @warn "The warm start puts (numerically) no mass on the box; starting from the naive point instead."
            μ0, Σ0 = copy(μ̃_v), copy(Σ̃_m)
        end
        _has_mass(μ0, Σ0, a_v, b_v) || _throw_no_mass()

        if chosen === :lbfgs
            return _unstandardise_result(stdz, _warn_unmet(_fit_mvnormal_lbfgs(μ̃_v, Σ̃_m, a_v, b_v, μ0, Σ0;
                                       ftarget = ftarget,
                                       time_limit = time_limit,
                                       iterations = iterations === nothing ? 50 : iterations,
                                       verbose = verbose), ftarget))
        else  # :bcd
            # Softmax draws use a separate seeded stream from the base-case
            # QMC (seed + 1) so both are reproducible and uncorrelated.
            bcd_rng = seed === nothing ? Random.default_rng() :
                      MersenneTwister(_seed_value(seed) + 1)   # wraps, never overflows
            return _unstandardise_result(stdz, _warn_unmet(_fit_mvnormal_bcd(μ̃_v, Σ̃_m, a_v, b_v, μ0, Σ0;
                                     ftarget = ftarget,
                                     iterations = iterations === nothing ? 30 : iterations,
                                     verbose = verbose,
                                     block_sizes = bcd_block_sizes,
                                     inner_iters = bcd_inner_iters,
                                     accept_by = bcd_accept_by,
                                     selection = bcd_selection,
                                     softmax_T = bcd_softmax_T,
                                     polish = bcd_polish,
                                     polish_iterations = bcd_polish_iterations,
                                     time_limit = time_limit,
                                     rng = bcd_rng), ftarget))
        end
    finally
        set_loss_gamma!(prev_gamma)
        prev_rng === nothing || set_kr_base_rng!(prev_rng)
    end
end

# A target is a mean and covariance of some law on the box: the mean lies
# strictly inside it and the covariance is symmetric positive definite.
# Anything else is not a target (and would make the naive start invalid).
# A seed as a non-negative machine word: MersenneTwister rejects negative
# seeds on Julia 1.10, and seed + 1 must not overflow. Non-negative seeds
# give the same stream as before.
_seed_value(seed::Integer) = seed % UInt

function _check_target(μ̃, Σ̃, a, b)
    all(isfinite, μ̃) && all(isfinite, Σ̃) ||
        throw(ArgumentError("the target mean and covariance must be finite"))
    all(a .< μ̃ .< b) || throw(ArgumentError(
        "the target mean must lie strictly inside the box [a, b]; got μ̃ = $(μ̃)"))
    issymmetric(Σ̃) || isapprox(Σ̃, Σ̃'; rtol = 1e-10) || throw(ArgumentError(
        "the target covariance must be symmetric"))
    isposdef(Symmetric(Matrix{Float64}(Σ̃))) || throw(ArgumentError(
        "the target covariance must be positive definite"))
    return nothing
end

# Loss at a start point, with numerical failures read as "no mass".
function _safe_loss(f)
    try
        return f()
    catch e
        _numerical_failure(e) || rethrow()
        return _LOSS_PENALTY
    end
end

# The fit cannot start where the box carries (numerically) no mass, since
# the loss is then not defined. The warm and naive starts rarely do this;
# a user-supplied start far from the box can.
function _check_start(L0)
    L0 < _LOSS_PENALTY || _throw_no_mass()
    return nothing
end

_throw_no_mass() = throw(ArgumentError(
    "the starting point puts (numerically) no mass on the box; " *
    "choose μ_init and Σ_init so that the box has positive probability"))

# Whether N(μ, Σ) puts (numerically) positive mass on [a, b]. One QMC box
# probability, cheap in any dimension, whereas the loss would build the
# full n-dimensional recursion (prohibitive on the :bcd path). A private
# fixed-seed RNG leaves the base-case stream of the fit untouched.
function _has_mass(μ, Σ, a, b)
    try
        Σs = Symmetric(0.5 .* (Σ .+ Σ'))
        isposdef(Σs) || return false
        p = if length(μ) == 1       # mvnormcdf needs n ≥ 2
            d1 = Normal(μ[1], sqrt(Σs[1, 1]))
            cdf(d1, b[1]) - cdf(d1, a[1])
        else
            mvnormcdf(MvNormal(μ, Matrix(Σs)), a, b;
                      m = 10_000, rng = MersenneTwister(0))[1]
        end
        return isfinite(p) && p >= eps(Float64)
    catch e
        _numerical_failure(e) || rethrow()
        return false
    end
end

# Joint LBFGS on the packed (μ, V) parameter vector (V: U with the log of its diagonal) with the explicit
# true-loss gradient. Equivalent to the "EXP-KR-MVN+WS" path in the paper.
function _fit_mvnormal_lbfgs(μ̃::Vector{Float64}, Σ̃::Matrix{Float64},
                             a::Vector{Float64}, b::Vector{Float64},
                             μ0::Vector{Float64}, Σ0::Matrix{Float64};
                             ftarget::Float64, time_limit::Float64,
                             iterations::Int, verbose::Bool)
    p0 = make_param_vec_from_μ_Σ(μ0, Σ0)
    fg!(F, G, p) = vector_fg_true_loss(F, G, p, a, b, μ̃, Σ̃)
    opts = Optim.Options(show_trace = verbose,
                         iterations = iterations,
                         time_limit = time_limit,
                         callback = s -> s.f_x < ftarget)   # Optim 2 renamed the state's value field to f_x
    t = @elapsed res = optimize(only_fg!(fg!), p0, LBFGS(), opts)
    μ_fit, Σ_fit = make_μ_Σ_from_param_vec(res.minimizer)
    info = (; method = :lbfgs,
              loss = res.minimum,
              time = t,
              iterations = res.iterations,
              converged = Optim.converged(res),
              res = res)
    return μ_fit, Symmetric(Σ_fit), info
end

function _fit_mvnormal_bcd(μ̃::Vector{Float64}, Σ̃::Matrix{Float64},
                           a::Vector{Float64}, b::Vector{Float64},
                           μ0::Vector{Float64}, Σ0::Matrix{Float64};
                           ftarget::Float64,
                           iterations::Int, verbose::Bool,
                           block_sizes::Vector{Int},
                           inner_iters::Int,
                           accept_by::Symbol,
                           selection::Symbol,
                           softmax_T::Float64,
                           polish::Bool = false,
                           polish_iterations::Int = 10,
                           time_limit::Float64 = 60.0,
                           rng::AbstractRNG = Random.default_rng())
    # `time_limit` is honoured by the BCD phase via the inner
    # per-iteration cap of `bcd_inner_iters` (outer cap `iterations`);
    # the optional polish phase honours it directly.
    # Monitoring matches the acceptance gate: with :full acceptance the
    # full n-dim loss is already computed every iteration, so it is also
    # the stopping criterion and the reported loss. With :marginal
    # acceptance the monitor is the sum of block-marginal residuals — a
    # proxy that never requires a full-dimension call.
    t = @elapsed begin
        μ_fit, Σ_fit, hist, picks = block_coord_descent(
            μ̃, Σ̃, a, b;
            μ_init = μ0, Σ_init = Σ0,
            block_sizes = block_sizes,
            max_iters = iterations,
            inner_iters = inner_iters,
            ftarget = ftarget,
            monitor_full_loss = (accept_by === :full),
            accept_by = accept_by,
            selection = selection,
            softmax_T = softmax_T,
            rng = rng,
            verbose = verbose)
    end
    loss_bcd = isempty(hist) ? NaN : hist[end]

    # Optional joint L-BFGS polish from the BCD endpoint. This is the
    # final step of Algorithm 2 in the paper: the BCD phase (with
    # marginal acceptance) drives a marginal-loss proxy, and the polish
    # closes the gap to the full n-dimensional loss. Feasible only where
    # a full-dimension Kan–Robotti gradient call is affordable.
    polished = false
    loss_full_before_polish = NaN
    if polish
        t_polish = @elapsed begin
            loss_full_before_polish = _full_moment_loss(μ_fit, Σ_fit,
                                                        a, b, μ̃, Σ̃)
            if loss_full_before_polish >= ftarget
                μ_fit, Σ_fit_sym, info_polish =
                    _fit_mvnormal_lbfgs(μ̃, Σ̃, a, b,
                                        μ_fit, Matrix(Σ_fit);
                                        ftarget = ftarget,
                                        time_limit = time_limit,
                                        iterations = polish_iterations,
                                        verbose = verbose)
                Σ_fit = Matrix(Σ_fit_sym)
                loss_bcd = info_polish.loss
                polished = true
            else
                # Polish unnecessary; the full loss was computed to decide
                # that, so report it rather than the marginal proxy.
                loss_bcd = loss_full_before_polish
            end
        end
        t += t_polish
    end

    info = (; method = :bcd,
              loss = loss_bcd,
              time = t,
              iterations = length(picks),
              hist = hist,
              picks = picks,
              polished = polished,
              loss_before_polish = loss_full_before_polish)
    return μ_fit, Symmetric(Σ_fit), info
end
