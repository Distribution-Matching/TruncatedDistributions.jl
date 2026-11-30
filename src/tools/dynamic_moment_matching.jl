# Dynamic (ODE-based) moment matching for *univariate* truncated distributions.
#
# Implements the method of
#
#   B. Liquet and Y. Nazarathy, "A dynamic view to moment matching of truncated
#   distributions", Statistics & Probability Letters 104 (2015) 87–93.
#   https://doi.org/10.1016/j.spl.2015.05.006
#
# Idea: to match the moments of a distribution truncated to a target interval
# [a, b] we follow a homotopy. With z ∈ (0, 1] define the expanding interval
#
#     (l_z, h_z) = ( a - (1-z)/z ,  b + (1-z)/z ).
#
# As z → 0 the interval → (-∞, ∞) (no truncation), where the moment-matching
# solution is explicit; at z = 1 it is the target [a, b]. Differentiating the
# moment-matching conditions in z gives an ODE for the parameter path θ(z) that
# keeps the desired moments fixed throughout. Solving it from z = ε to z = 1
# yields the parameters of the untruncated distribution that, once truncated to
# [a, b], has the requested moments — and, as a bonus, the whole trajectory
# solves the family of problems for every intermediate truncation interval.
#
# This is a *tool* operating on univariate location-scale and exponential
# families; it is independent of the multivariate truncated-normal machinery in
# the rest of the package.
#
# ─────────────────────────────────────────────────────────────────────────────
# Implementation notes
#
# * We integrate in the reparameterisation s = (1-z)/z, so that l_z = a - s and
#   h_z = b + s. This cancels the 1/z² factor that appears in the z-form of the
#   ODE (that factor is the bound velocity dh_z/dz = -1/z²), removing the
#   stiffness near z = 0 and letting a plain fixed-step RK4 reach the published
#   trajectories to ~1e-9. No external ODE solver is required.
#
# * NB — typo in the paper. The closed-form coefficients p_i are given correctly
#   by the *general* Eq. (11), p_i = θ₂²(h_i - l_i - i·n_{i-1}), but the explicit
#   list printed at the bottom of p. 91 drops the integer factor i: it shows
#   p₂ = θ₂²(h₂ - l₂ - n₀m₁*) and p₃ = θ₂²(h₃ - l₃ - n₀m₂*), which should read
#   -2n₀m₁* and -3n₀m₂* respectively. The code below uses the correct Eq. (11)
#   form (the `i` multiplier in `_p`); with the printed coefficients the scale
#   ODE produces NaNs and does not reproduce the paper's own Fig. 2.

"""
    DynamicMomentMatch

Result of a dynamic (ODE-based) moment-matching solve. Holds the full parameter
trajectory `θ(z)` along the homotopy as well as the endpoint solution at `z = 1`.

Fields:
- `family::Symbol`         — `:locationscale` or `:exponential`.
- `a::Float64`, `b::Float64` — the target truncation interval `[a, b]`.
- `z::Vector{Float64}`     — homotopy values where the path was recorded (ascending; last is `1.0`).
- `params::Vector{Vector{Float64}}` — parameter vector at each `z`. For
  `:locationscale` each entry is `[location, scale]`; for `:exponential` each is `[rate]`.

Use [`solution`](@ref) for the endpoint parameters at `z = 1`.
"""
struct DynamicMomentMatch
    family::Symbol
    a::Float64
    b::Float64
    z::Vector{Float64}
    params::Vector{Vector{Float64}}
end

"""
    solution(r::DynamicMomentMatch)

Return the fitted parameters at `z = 1` (the target interval). A `[location, scale]`
vector for a location-scale fit, or `[rate]` for an exponential fit.
"""
solution(r::DynamicMomentMatch) = r.params[end]

function Base.show(io::IO, r::DynamicMomentMatch)
    p = solution(r)
    if r.family === :locationscale
        print(io, "DynamicMomentMatch(location-scale on [", r.a, ", ", r.b,
                  "]: location=", p[1], ", scale=", p[2], ")")
    else
        print(io, "DynamicMomentMatch(exponential on [", r.a, ", ", r.b,
                  "]: rate=", p[1], ")")
    end
end

# Starting point of the homotopy. The paper starts at z = ε, i.e. s = (1-ε)/ε
# in the units of x. That is only "far out" when the problem lives on a scale
# of order one, so the start is moved further out, to s = `reach`·`scale`, when
# the problem's own scale requires it. Returns S0 and the corresponding z0.
function _homotopy_start(ε::Float64, scale::Float64; reach::Float64 = 100.0)
    S0 = max((1 - ε) / ε, reach * scale)
    return S0, 1 / (1 + S0)
end

function _check_homotopy_args(epsilon, nsteps)
    (isfinite(epsilon) && 0 < epsilon < 1) ||
        throw(ArgumentError("epsilon must lie in (0, 1), got $epsilon"))
    nsteps >= 1 || throw(ArgumentError("nsteps must be at least 1, got $nsteps"))
    return nothing
end

# Fixed-step RK4 in s, integrating from s = S0 (z = z0) down to s = 0 (z = 1).
# `rhs(θ, s)` returns dθ/ds. Records the parameter vector at each requested z in
# `z_save`, plus always the endpoint z = 1. The s-axis is cut at the
# checkpoints and each piece gets its share of the `nsteps` steps, so every
# recorded value has the full RK4 accuracy rather than that of the nearest
# grid point.
function _integrate_homotopy(rhs, θ0::Vector{Float64}, S0::Float64, nsteps::Int,
                             z_save::AbstractVector{<:Real})
    z0 = 1 / (1 + S0)
    for z in z_save
        (z0 <= z <= 1) || throw(ArgumentError(
            "save_z values must lie in [z0, 1] = [$z0, 1], where z0 is the start " *
            "of the homotopy; got $z"))
    end
    zs = sort!(unique(vcat(Float64.(z_save), 1.0)))      # ascending z
    s_targets = [(1 - z) / z for z in zs]                # descending s
    rec_params = Vector{Vector{Float64}}(undef, length(zs))
    θ = copy(θ0)
    s = S0
    for k in eachindex(zs)                               # smallest z, largest s, first
        Δ = s - s_targets[k]
        if Δ > 0
            m = max(1, ceil(Int, nsteps * Δ / S0))
            h = Δ / m
            for _ in 1:m
                k1 = rhs(θ,                 s)
                k2 = rhs(θ .- (h/2) .* k1,  s - h/2)
                k3 = rhs(θ .- (h/2) .* k2,  s - h/2)
                k4 = rhs(θ .- h     .* k3,  s - h)
                θ  = θ .- (h/6) .* (k1 .+ 2 .* k2 .+ 2 .* k3 .+ k4)
                s -= h
            end
            s = s_targets[k]                             # remove round-off drift
        end
        rec_params[k] = copy(θ)
    end
    return zs, rec_params
end

"""
    dynamic_fit_locationscale(mean, std, a, b; kernel=Normal(),
                              epsilon=0.01, nsteps=200_000, save_z=Float64[],
                              rtol=1e-6)

Find the location and scale of a location-scale distribution
`f(x) = (1/scale)·φ((x-location)/scale)`, with symmetric base density `φ` given by
`kernel`, such that **truncating it to `[a, b]` yields the requested `mean` and
standard deviation `std`**. Uses the dynamic (ODE) method of Liquet & Nazarathy (2015).

`kernel` may be any continuous `Distributions.UnivariateDistribution` that is
symmetric about its mean and has a finite variance (default `Normal()`). The
tests validate the Normal, Laplace, Logistic, and Student-t kernels.
Heavier tails need a smaller `epsilon` (the Student-t with 4 degrees of
freedom needs about `epsilon = 5e-4`), since the homotopy starts from a law
truncated to a wide but finite interval.

`a`/`b` may be `-Inf`/`Inf` for one-sided truncation. The target needs
`a < mean < b` and `std^2 ≤ (b - mean)(mean - a)`. `epsilon` is the
starting value of the homotopy parameter `z`; the start is moved further out
when the problem's scale (`std`) calls for it. `nsteps` is the number of RK4
steps and `save_z` an optional list of intermediate `z`-values at which to
record the path.

The fitted law's truncated mean and standard deviation are checked against
the target, and a warning is given when either misses it by more than
`rtol·std`, which happens for an unattainable target or a too-large `epsilon`.

Returns a [`DynamicMomentMatch`](@ref); call [`solution`](@ref) for `[location, scale]`.
"""
function dynamic_fit_locationscale(mean::Real, std::Real, a::Real, b::Real;
                                   kernel = Normal(),
                                   epsilon::Real = 0.01,
                                   nsteps::Int = 200_000,
                                   save_z = Float64[],
                                   rtol::Real = 1e-6)
    a < b || throw(ArgumentError("require a < b, got a=$a, b=$b"))
    (isfinite(std) && std > 0) || throw(ArgumentError("std must be finite and positive, got $std"))
    (isfinite(mean) && a < mean < b) ||
        throw(ArgumentError("the mean must lie strictly inside (a, b) = ($a, $b), got $mean"))
    std^2 <= (b - mean) * (mean - a) || throw(ArgumentError(
        "infeasible target: a law on [$a, $b] with mean $mean has variance at most " *
        "(b - mean)(mean - a) = $((b - mean) * (mean - a)), got std^2 = $(std^2)"))
    _check_homotopy_args(epsilon, nsteps)
    kσ = Distributions.std(kernel)
    (isfinite(kσ) && kσ > 0) || throw(ArgumentError(
        "the kernel must have a finite, positive standard deviation, got $kσ"))
    kμ = Distributions.mean(kernel)

    μ  = float(mean)
    m1 = μ                       # target first raw moment   (m₁*)
    m2 = std^2 + μ^2             # target second raw moment  (m₂*)
    af = float(a); bf = float(b)

    F(x, t1, t2) = cdf(kernel, (x - t1) / t2)
    f(x, t1, t2) = pdf(kernel, (x - t1) / t2) / t2

    # dθ/ds for θ = [location, scale]; see header note (Eq. 11 form, with the i factor).
    function rhs(u, s)
        ll = af - s
        hh = bf + s
        n0 = F(hh, u[1], u[2]) - F(ll, u[1], u[2])
        # boundary terms x^i f(x); vanish at ±∞
        _l(i) = isinf(ll) ? 0.0 : ll^i * f(ll, u[1], u[2])
        _h(i) = isinf(hh) ? 0.0 : hh^i * f(hh, u[1], u[2])
        l0, l1, l2, l3 = _l(0), _l(1), _l(2), _l(3)
        h0, h1, h2, h3 = _h(0), _h(1), _h(2), _h(3)
        _p(i, hi, li) = u[2]^2 * (hi - li - i * (i == 0 ? 0.0 : (i == 1 ? 1.0 : (i == 2 ? m1 : m2))) * n0)
        p0 = _p(0, h0, l0); p1 = _p(1, h1, l1); p2 = _p(2, h2, l2); p3 = _p(3, h3, l3)
        _c(i, hi, li, mi) = hi + li - mi * (h0 + l0)
        c1 = _c(1, h1, l1, m1); c2 = _c(2, h2, l2, m2)
        Δ  = (p2 * (p1*m1 + p0*m2) - p1^2*m2 - p0*p3*m1 + p3*p1 - p2^2) / u[2]^5
        K  = -1 / (u[2]^3 * Δ)        # the 1/z² has been cancelled by the s-reparam
        L1 = c2 * (p0*m1*u[1] - p1*(m1 + u[1]) + p2) - c1 * ((p0*m2 - p2)*u[1] - p1*m2 + p3)
        L2 = u[2] * (c2 * (p0*m1 - p1) - c1 * (p0*m2 - p2))
        return [K * L1, K * L2]
    end

    # Untruncated solution at the start: scale matches the std, and the
    # location offsets the kernel's own mean.
    θs = std / kσ
    θ0 = [μ - θs * kμ, θs]
    S0, _ = _homotopy_start(float(epsilon), float(std))
    zs, params = _integrate_homotopy(rhs, θ0, S0, nsteps, save_z)
    r = DynamicMomentMatch(:locationscale, af, bf, zs, params)

    # Check the fitted law against the target.
    loc, sc = solution(r)
    if !(isfinite(loc) && isfinite(sc) && sc > 0)
        @warn "dynamic_fit_locationscale: the homotopy diverged (location=$loc, scale=$sc); " *
              "the target may be unattainable for this kernel, or epsilon too large"
    else
        g(x) = pdf(kernel, (x - loc) / sc) / sc
        Z  = hcubature_inf(x -> g(x[1]),          [af], [bf]; rtol = 1e-10, maxevals = 10^6)[1]
        M1 = hcubature_inf(x -> x[1] * g(x[1]),   [af], [bf]; rtol = 1e-10, maxevals = 10^6)[1] / Z
        M2 = hcubature_inf(x -> x[1]^2 * g(x[1]), [af], [bf]; rtol = 1e-10, maxevals = 10^6)[1] / Z
        sd = sqrt(max(M2 - M1^2, 0.0))
        err = max(abs(M1 - μ), abs(sd - std))
        err <= rtol * std || @warn "dynamic_fit_locationscale: the fitted law misses the " *
            "target by $err (mean $M1 vs $μ, std $sd vs $std); the target may be " *
            "unattainable for this kernel, or epsilon too large"
    end
    return r
end

"""
    dynamic_fit_exponential(mean, b; epsilon=0.01, nsteps=200_000, save_z=Float64[])

Find the `rate` of an exponential distribution `f(x) = rate·exp(-rate·x)`, `x ≥ 0`,
such that **truncating it to `[0, b]` yields the requested `mean`**. Uses the
dynamic (ODE) method of Liquet & Nazarathy (2015), §2.

The exponential is a one-parameter, *non* location-scale family, so it follows a
separate scalar ODE `dθ/dz = (1/z²)·c₁/B₁₁` with closed-form coefficients. A
target is feasible only if `0 < mean < b/2`. The homotopy starts at `z = epsilon`,
or further out when the problem's scale (`mean`) calls for it. Returns a
[`DynamicMomentMatch`](@ref); call [`solution`](@ref) for `[rate]`.
"""
function dynamic_fit_exponential(mean::Real, b::Real;
                                 epsilon::Real = 0.01,
                                 nsteps::Int = 200_000,
                                 save_z = Float64[])
    m = float(mean)
    bf = float(b)
    (isfinite(bf) && 0 < m < bf / 2) || throw(ArgumentError(
        "infeasible target: need 0 < mean < b/2 with b finite, got mean=$m, b=$bf"))
    _check_homotopy_args(epsilon, nsteps)

    # B₁₁ = ∫₀ᴴ (x - m)·e^{-θx}·(1 - θx) dx. For θH ≥ 1 by the closed-form
    # antiderivatives J₀, J₁, J₂ of x^k e^{-θx}. For small θH these cancel
    # badly (the rate tends to 0 as the mean tends to b/2), so there we use
    # the power series of e^{-θx}(1 - θx) = Σ_j (-1)^j (j+1)/j! (θx)^j,
    # integrated term by term, with the j = 0 term written as H(H/2 - m).
    function B11(θ, H)
        x = θ * H
        if x >= 1
            e  = exp(-x)
            J0 = -expm1(-x) / θ
            J1 = (1 - (1 + x) * e) / θ^2
            J2 = (2 - (2 + 2x + x^2) * e) / θ^3
            return -θ*J2 + (1 + m*θ)*J1 - m*J0
        end
        acc = H * (H / 2 - m)
        xj = 1.0; fact = 1.0
        for j in 1:60
            xj *= x; fact *= j
            term = (-1)^j * (j + 1) / fact * xj * H * (H / (j + 2) - m / (j + 1))
            acc += term
            abs(term) <= eps(Float64) * abs(acc) && break
        end
        return acc
    end
    # dθ/ds; lower bound is the support edge 0 (density there does not move with z),
    # so only the upper boundary h_z = b + s contributes to c₁.
    function rhs(u, s)
        θ = u[1]
        H = bf + s
        c1 = (H - m) * θ * exp(-θ * H)
        return [-c1 / B11(θ, H)]
    end

    θ0 = [1 / m]                  # untruncated solution: rate = 1/mean
    S0, _ = _homotopy_start(float(epsilon), m)
    zs, params = _integrate_homotopy(rhs, θ0, S0, nsteps, save_z)
    # The integration error is absolute, about 1e-9, which is large relative
    # to the rate when the mean is near b/2 and the rate near 0. Polish the
    # endpoint by Newton's method on the exact equation mean(θ) = m.
    params[end] = [_polish_exponential_rate(params[end][1], m, bf)]
    return DynamicMomentMatch(:exponential, 0.0, bf, zs, params)
end

# Mean of Exponential(rate θ) truncated to [0, b], as b·g(θb) with
# g(x) = 1/x - 1/(eˣ - 1), and its derivative in θ; a series for small x.
function _trunc_exp_mean_and_slope(θ, b)
    x = θ * b
    if abs(x) < 0.1
        g  = 0.5 - x / 12 + x^3 / 720 - x^5 / 30240
        g′ = -1 / 12 + x^2 / 240 - x^4 / 6048
    else
        em = expm1(x)
        g  = 1 / x - 1 / em
        g′ = -1 / x^2 + (em + 1) / em^2
    end
    return b * g, b^2 * g′
end

function _polish_exponential_rate(θ, m, b; maxiter = 20)
    isfinite(θ) && θ > 0 || return θ
    for _ in 1:maxiter
        M, dM = _trunc_exp_mean_and_slope(θ, b)
        step = (M - m) / dM
        θn = θ - step
        θn > 0 || (θn = θ / 2)                    # stay in the feasible half-line
        done = abs(θn - θ) <= 4eps(θ)
        θ = θn
        done && break
    end
    return θ
end
