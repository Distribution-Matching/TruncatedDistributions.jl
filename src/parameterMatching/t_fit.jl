# Moment matching for the box-truncated multivariate Student-t with fixed
# degrees of freedom ν.
#
# Same loss and (μ, V) chart as the Gaussian, Σ⁻¹ = UᵀU with V_kk = log U_kk
# and V_kl = U_kl for k < l. The t score is
# the Gaussian one with the quadratic-form terms weighted by
# w(Q) = (n+ν)/(ν+Q), and w·f_ν(·; μ, Σ) = f_{ν+2}(·; μ, Σ♯) with
# Σ♯ = ν Σ / (ν+2) (the degrees-of-freedom shift). So
#
#   ∂m_α/∂μ_k   = Σ_j [UᵀU]_{kj} (m♯_{α,j} − μ_j m♯_α),
#   ∂m_α/∂V_kl  = δ_kl m_α − ρ_kl Σ_{s≥k} U_ks J♯(α, s, l),
#
# with ρ_kk = U_kk and ρ_kl = 1 for k < l,
#
# and with m♯ the raw moments of the truncated t_{ν+2}(μ, Σ♯) and J♯ the
# corresponding centred second-order combination. Everything downstream
# (quotient and chain rule into L) is identical to `grad_true_loss`.
#
# One recursion tree serves both laws: the helper node of the t_{ν+2}(μ, Σ♯)
# recursion is t_ν(μ, (ν+2)/ν · Σ♯) = t_ν(μ, Σ) at order 2, which is exactly
# the law whose mean and covariance are being matched.

"""
    TMomentPair

The two box-truncated Student-t laws the moment-matching gradient needs,
sharing one recursion tree: `sharp`, the `t_{ν+2}(μ, νΣ/(ν+2))` law with
raw moments up to order 4, and `base`, the `t_ν(μ, Σ)` law (its helper
node) with raw moments up to order 2. Built by
[`t_moment_matching_pair`](@ref).
"""
struct TMomentPair
    ν::Float64
    μ::Vector{Float64}
    sharp::BoxTruncatedMvTRecursiveMomentsState
    base::BoxTruncatedMvTRecursiveMomentsState
end

"""
    t_moment_matching_pair(ν, μ, Σ, a, b) -> TMomentPair

Build the shared recursion for the truncated `t_ν(μ, Σ)` law on the box
`[a, b]` (moments to order 2) and its degrees-of-freedom-shifted companion
`t_{ν+2}(μ, νΣ/(ν+2))` (moments to order 4). On a box that is unbounded
in some coordinate this requires `ν > 2`.
"""
function t_moment_matching_pair(ν::Real, μ::AbstractVector, Σ::AbstractMatrix,
                                a::AbstractVector, b::AbstractVector)
    ν > 0 || throw(ArgumentError("degrees of freedom must be positive; got ν = $ν"))
    if any(isinf, a) || any(isinf, b)
        ν > 2 || throw(ArgumentError(
            "moment matching a t_ν on an unbounded box needs ν > 2; got ν = $ν"))
    end
    r = BoxTruncationRegion(Vector{Float64}(a), Vector{Float64}(b))
    Σs = (ν / (ν + 2)) .* Matrix{Float64}(Σ)
    sharp = BoxTruncatedMvTRecursiveMomentsState(ν + 2, μ, Σs, r, 4)
    base = sharp.helper
    return TMomentPair(Float64(ν), Vector{Float64}(μ), sharp, base)
end

# Raw moment ∫_A x_{inds} f dx of a recursion state, indexed by a list of
# coordinates (repetitions allowed) rather than a multi-index.
function _mt(s::BoxTruncatedMvTRecursiveMomentsState, inds)
    κ = zeros(Int, s.n)
    for i in inds
        κ[i] += 1
    end
    return raw_moment(s, κ)
end

# ∂m_α/∂μ (length n) and ∂m_α/∂V (upper triangular n×n) for the base law,
# using the shifted law for the score-generated terms.
function _t_moment_grad(P::TMomentPair, U, UᵀU, inds::Vector{Int})
    n = P.base.n
    μ = P.μ
    s♯ = P.sharp
    m♯ = _mt(s♯, inds)
    m♯1 = [_mt(s♯, vcat(inds, j)) for j in 1:n]
    g_μ = UᵀU * (m♯1 .- μ .* m♯)
    # J♯(s, l) = ∫ x^α (x_s − μ_s)(x_l − μ_l) f♯
    J = [_mt(s♯, vcat(inds, [s, l])) - μ[s] * m♯1[l] - μ[l] * m♯1[s] + μ[s] * μ[l] * m♯
         for s in 1:n, l in 1:n]
    mp = _mt(P.base, inds)
    g_V = zeros(n, n)
    for k in 1:n, l in k:n
        ρ = k == l ? U[k, k] : 1.0
        acc = k == l ? mp : 0.0
        for s in k:n
            acc -= ρ * U[k, s] * J[s, l]
        end
        g_V[k, l] = acc
    end
    return g_μ, g_V
end

"""
    moment_loss_t(P::TMomentPair, μ̃, Σ̃)

The averaged moment-matching loss
`L = ½·(1/n)‖μA − μ̃‖² + γ·½·(1/n²)‖ΣA − Σ̃‖²_F` for the
truncated `t_ν` law held in `P`.
"""
function moment_loss_t(P::TMomentPair, μ̃::AbstractVector, Σ̃::AbstractMatrix)
    s = P.base
    n = s.n
    m0 = _mt(s, Int[])
    (!isfinite(m0) || m0 < eps(Float64)) && return _LOSS_PENALTY
    m1 = [_mt(s, [i]) for i in 1:n]
    m2 = [_mt(s, [i, j]) for i in 1:n, j in 1:n]
    μA = m1 ./ m0
    ΣA = m2 ./ m0 .- μA * μA'
    L = 0.5 * (_mean_weight(n) * sum(abs2, μA .- μ̃) +
               _cov_weight(n)  * sum(abs2, ΣA .- Σ̃))
    return isfinite(L) ? L : _LOSS_PENALTY
end

"""
    grad_true_loss_t(P::TMomentPair, U, μ̃, Σ̃) -> (g_μ, g_V)

Gradient of the truncated-t moment-matching loss with respect to `μ` and
the upper-triangular `V` (`UᵀU = Σ⁻¹`, `V_kk = log U_kk`, `V_kl = U_kl` for
`k < l`), assembled in closed form from the
truncated `t_ν` moments of order ≤ 2 and the truncated `t_{ν+2}` moments
of order ≤ 4 held in `P` (see [`t_moment_matching_pair`](@ref)).
"""
function grad_true_loss_t(P::TMomentPair, U::AbstractMatrix,
                          μ̃::AbstractVector, Σ̃::AbstractMatrix)
    s = P.base
    n = s.n
    U = Matrix{Float64}(U)
    UᵀU = U' * U
    m0 = _mt(s, Int[])
    m1 = [_mt(s, [i]) for i in 1:n]
    m2 = [_mt(s, [i, j]) for i in 1:n, j in 1:n]
    μA = m1 ./ m0
    ΣA = m2 ./ m0 .- μA * μA'

    ∂m0_μ, ∂m0_V = _t_moment_grad(P, U, UᵀU, Int[])
    ∂m1 = [_t_moment_grad(P, U, UᵀU, [i]) for i in 1:n]
    ∂m2 = Matrix{Tuple{Vector{Float64},Matrix{Float64}}}(undef, n, n)
    for i in 1:n, j in i:n
        ∂m2[i, j] = _t_moment_grad(P, U, UᵀU, [i, j])
        ∂m2[j, i] = ∂m2[i, j]
    end

    ∂μA_μ = [(∂m1[i][1] .- μA[i] .* ∂m0_μ) ./ m0 for i in 1:n]
    ∂μA_V = [(∂m1[i][2] .- μA[i] .* ∂m0_V) ./ m0 for i in 1:n]

    w1 = _mean_weight(n)
    w2 = _cov_weight(n)
    g_μ = zeros(n)
    g_V = zeros(n, n)
    for i in 1:n
        g_μ .+= w1 .* (μA[i] - μ̃[i]) .* ∂μA_μ[i]
        g_V .+= w1 .* (μA[i] - μ̃[i]) .* ∂μA_V[i]
    end
    for i in 1:n, j in 1:n
        r = w2 * (ΣA[i, j] - Σ̃[i, j])
        iszero(r) && continue
        ∂ΣA_μ = (∂m2[i, j][1] ./ m0) .- (m2[i, j] / m0^2) .* ∂m0_μ .-
                μA[j] .* ∂μA_μ[i] .- μA[i] .* ∂μA_μ[j]
        ∂ΣA_V = (∂m2[i, j][2] ./ m0) .- (m2[i, j] / m0^2) .* ∂m0_V .-
                μA[j] .* ∂μA_V[i] .- μA[i] .* ∂μA_V[j]
        g_μ .+= r .* ∂ΣA_μ
        g_V .+= r .* ∂ΣA_V
    end
    return g_μ, g_V
end

function _unpack_μ_U_Σ(p::Vector{Float64})
    n = n_from_param_size(length(p))
    μ = p[1:n]
    U = _U_from_param_vec(p)
    Ui = inv(UpperTriangular(U))
    Σ = Matrix(Ui * Ui')
    Σ = 0.5 .* (Σ .+ Σ')
    Σ[diagind(Σ)] .+= eps(Float64) * (tr(Σ) + 1.0)
    return μ, U, Σ
end

"""
    vector_moment_loss_t(p, ν, a, b, μ̃, Σ̃)

The truncated-t moment-matching loss at the packed `(μ, V)` vector `p`
(layout of `make_param_vec_from_μ_U`).
"""
function vector_moment_loss_t(p::Vector{Float64}, ν, a, b, μ̃, Σ̃)
    _param_vec_admissible(p) || return _LOSS_PENALTY
    μ, _, Σ = _unpack_μ_U_Σ(p)
    s = BoxTruncatedMvTRecursiveMomentsState(ν, μ, Σ,
            BoxTruncationRegion(Vector{Float64}(a), Vector{Float64}(b)), 2)
    P = TMomentPair(Float64(ν), μ, s, s)
    return moment_loss_t(P, μ̃, Σ̃)
end

"""
    vector_fg_true_loss_t(F, G, p, ν, a, b, μ̃, Σ̃)

Optim `only_fg!` entry point for the truncated-t moment-matching loss and
its closed-form gradient on the packed `(μ, V)` vector. One shared
recursion serves the loss and the gradient.
"""
function vector_fg_true_loss_t(F, G, p::Vector{Float64}, ν, a, b, μ̃, Σ̃)
    try
        return _vector_fg_true_loss_t(F, G, p, ν, a, b, μ̃, Σ̃)
    catch e
        _numerical_failure(e) || rethrow()
        return _guard_fg(F, G, Inf)
    end
end

function _vector_fg_true_loss_t(F, G, p::Vector{Float64}, ν, a, b, μ̃, Σ̃)
    if !_param_vec_admissible(p)
        G !== nothing && fill!(G, 0.0)
        return F !== nothing ? _LOSS_PENALTY : nothing
    end
    μ, U, Σ = _unpack_μ_U_Σ(p)
    P = t_moment_matching_pair(ν, μ, Σ, a, b)
    L = moment_loss_t(P, μ̃, Σ̃)
    if G !== nothing && L < _LOSS_PENALTY
        g_μ, g_V = grad_true_loss_t(P, U, μ̃, Σ̃)
        G .= _pack_μ_V(g_μ, g_V)
    end
    return _guard_fg(F, G, L)
end

"""
    warm_start_diagonal_t(ν, μ̃, Σ̃, a, b) -> (μ_ws, Σ_ws)

Coordinate-wise warm start for the truncated multivariate-t
moment-matching problem: the analogue of [`warm_start_diagonal`](@ref)
with each axis fitted as a univariate truncated `t_ν(μ_i, σ_i²)` by
`DistributionsFactories.truncated_locscale_params(TDist(ν), ...)`, and the
correlation matrix of `Σ̃` kept.

Throws `DistributionsFactories.InfeasibleMomentsError` if some axis has no
univariate solution (or, on a two-sided axis, if the solver fails).
"""
function warm_start_diagonal_t(ν::Real, μ̃::AbstractVector, Σ̃::AbstractMatrix,
                               a::AbstractVector, b::AbstractVector)
    return _warm_start_diagonal(TDist(ν), μ̃, Σ̃, a, b)
end

"""
    fit_mvt(ν, μ̃, Σ̃, a, b; ...)

Find a location `μ` and scale matrix `Σ` such that the multivariate
Student-t `t_ν(μ, Σ)` (fixed degrees of freedom `ν`) truncated to the box
`[a, b]` has mean `μ̃` and covariance `Σ̃`. Returns `(μ, Σ, info)`.

The solver is joint LBFGS over the packed `(μ, V)` vector (`UᵀU = Σ⁻¹`,
`V` is `U` with the log of its diagonal)
with the closed-form gradient of the paper: the truncated `t_ν` moments of
order ≤ 2 and the truncated `t_{ν+2}(μ, νΣ/(ν+2))` moments of order ≤ 4,
both from one Kan–Robotti-type recursion tree. As in
[`fit_mvnormal`](@ref), the fit solves the standardised problem (see
[`standardise`](@ref)) and maps the solution back, and the loss,
`info.loss`, `ftarget` and the meaning of `gamma` are those of the
standardised problem. Unlike the Gaussian case, the
matching equations are not likelihood equations here.

On a box that is unbounded in some coordinate, `ν > 2` is required (the
covariance must exist). Invalid targets throw an `ArgumentError`, as
for [`fit_mvnormal`](@ref).

# Keyword arguments

* `μ_init`, `Σ_init` — starting point; default is the coordinate warm start
  [`warm_start_diagonal_t`](@ref), or the naive point `(μ̃, Σ̃)`, with a
  warning, if some axis has no univariate solution.
* `ftarget`    — stop when the loss falls below this (default `1e-4`);
  a warning is issued if the fit ends above it.
* `gamma`      — covariance-term weight (default `1`).
* `seed`       — seed the base-case RNG for a reproducible fit.
* `time_limit` — seconds (default 60).
* `iterations` — LBFGS iteration cap (default 50).
* `verbose`    — print the LBFGS trace.

# Example

```julia
μ, Σ, info = fit_mvt(5.0, [0.1, -0.1], [0.4 0.05; 0.05 0.4],
                     [-1.0, -1.5], [1.5, Inf])
```
"""
function fit_mvt(ν::Real, μ̃::AbstractVector, Σ̃::AbstractMatrix,
                 a::AbstractVector, b::AbstractVector;
                 μ_init::Union{Nothing,AbstractVector} = nothing,
                 Σ_init::Union{Nothing,AbstractMatrix} = nothing,
                 ftarget::Float64 = 1e-4,
                 time_limit::Float64 = 60.0,
                 iterations::Int = 50,
                 verbose::Bool = false,
                 gamma::Real = 1.0,
                 seed::Union{Nothing,Integer} = nothing)
    n = length(μ̃)
    size(Σ̃) == (n, n) ||
        throw(DimensionMismatch("Σ̃ must be $(n)×$(n); got $(size(Σ̃))"))
    length(a) == n == length(b) ||
        throw(DimensionMismatch("a, b must have length $(n)"))
    all(a .< b) || throw(ArgumentError("each a[i] must be strictly less than b[i]"))
    _check_target(μ̃, Σ̃, a, b)
    ν > 0 || throw(ArgumentError("degrees of freedom must be positive; got ν = $ν"))
    if any(isinf, a) || any(isinf, b)
        ν > 2 || throw(ArgumentError(
            "moment matching a t_ν on an unbounded box needs ν > 2; got ν = $ν"))
    end
    # Solve the standardised problem and map the solution back; see
    # `standardise` and `fit_mvnormal`.
    stdz, μ̃_v, Σ̃_m, a_v, b_v = standardise(μ̃, Σ̃, a, b)
    μ_init, Σ_init = standardise_params(stdz, μ_init, Σ_init)

    prev_gamma = set_loss_gamma!(gamma)
    if Σ_init !== nothing
        isposdef(Symmetric(0.5 .* (Matrix{Float64}(Σ_init) .+ Matrix{Float64}(Σ_init)'))) ||
            throw(ArgumentError("Σ_init must be symmetric positive definite"))
    end
    prev_rng = seed === nothing ? nothing : set_kr_base_rng!(MersenneTwister(_seed_value(seed)))
    try
        from_ws = μ_init === nothing && Σ_init === nothing
        t_ws = @elapsed if μ_init === nothing || Σ_init === nothing
            μ_ws, Σ_ws = _warm_start_or_naive(
                () -> warm_start_diagonal_t(ν, μ̃_v, Σ̃_m, a_v, b_v),
                μ̃_v, (ν > 2 ? (ν - 2) / ν : 1.0) .* Σ̃_m)
            μ_init === nothing && (μ_init = μ_ws)
            Σ_init === nothing && (Σ_init = Σ_ws)
        end
        p0 = make_param_vec_from_μ_Σ(collect(Float64, μ_init), Matrix{Float64}(Σ_init))
        if from_ws && !(_safe_loss(() -> vector_moment_loss_t(p0, ν, a_v, b_v, μ̃_v, Σ̃_m)) < _LOSS_PENALTY)
            @warn "The warm start puts (numerically) no mass on the box; starting from the naive point instead."
            p0 = make_param_vec_from_μ_Σ(μ̃_v, (ν > 2 ? (ν - 2) / ν : 1.0) .* Σ̃_m)
        end
        _check_start(_safe_loss(() -> vector_moment_loss_t(p0, ν, a_v, b_v, μ̃_v, Σ̃_m)))
        fg!(F, G, p) = vector_fg_true_loss_t(F, G, p, ν, a_v, b_v, μ̃_v, Σ̃_m)
        opts = Optim.Options(show_trace = verbose, iterations = iterations,
                             time_limit = time_limit,
                             callback = s -> s.f_x < ftarget)
        t = @elapsed res = optimize(only_fg!(fg!), p0, LBFGS(), opts)
        μ_fit, _, Σ_fit = _unpack_μ_U_Σ(res.minimizer)
        _warn_t_scale(Σ_fit)
        info = (; method = :lbfgs, loss = res.minimum, time = t + t_ws,
                  iterations = res.iterations, converged = Optim.converged(res),
                  res = res)
        return _unstandardise_result(stdz,
                                     _warn_unmet((μ_fit, Symmetric(Σ_fit), info), ftarget))
    finally
        set_loss_gamma!(prev_gamma)
        prev_rng === nothing || set_kr_base_rng!(prev_rng)
    end
end

# On the standardised scale a fitted t scale matrix with a very large
# diagonal means L-BFGS has walked far out, typically towards an
# unattainable target. There the t recursion multiplies small differences
# of base-case integrals by the scale, so its moments, and the reported
# loss, lose accuracy (at a scale of 1e4 a variance of 1/3 came out as
# 0.67). Warn rather than report a possibly false success.
const _T_SCALE_LIMIT = 1e3

function _warn_t_scale(Σᶻ)
    s = maximum(diag(Σᶻ))
    s > _T_SCALE_LIMIT && @warn "The fitted Student-t scale matrix is very large on the " *
        "standardised scale (largest diagonal entry $(s)). There the truncated " *
        "moments of the recursion lose accuracy, so info.loss may be unreliable, " *
        "and the target may be unattainable."
    return nothing
end
