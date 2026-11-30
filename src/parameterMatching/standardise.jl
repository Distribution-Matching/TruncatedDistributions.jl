# Standardisation of a moment-matching problem.
#
# The change of variables z = D̃⁻¹(x − μ̃), with D̃ the diagonal matrix of
# target standard deviations, maps the box [a, b] to a box, an elliptical
# law to one with the same generator, and commutes with truncation. The
# fits solve the standardised problem, whose target is (0, R̃) with R̃ the
# target correlation matrix, and map the solution back. The solution does
# not depend on the coordinates, but the loss does: on the standardised
# scale its residuals are in units of target standard deviations and on
# the scale of correlations, so a loss value means the same on every
# problem.

"""
    Standardisation(μ̃, Σ̃)

The change of variables `z = D̃⁻¹(x − μ̃)` with
`D̃ = Diagonal(sqrt.(diag(Σ̃)))`, built from a target mean `μ̃` and target
covariance `Σ̃`. Fields: `shift` (`= μ̃`) and `scale` (the target standard
deviations).

Apply it with [`standardise_box`](@ref), [`standardise_params`](@ref) and
[`unstandardise_params`](@ref), or standardise a whole problem at once
with [`standardise`](@ref).
"""
struct Standardisation
    shift::Vector{Float64}
    scale::Vector{Float64}
    function Standardisation(shift::Vector{Float64}, scale::Vector{Float64})
        length(shift) == length(scale) ||
            throw(DimensionMismatch("shift and scale must have the same length"))
        all(s -> isfinite(s) && s > 0, scale) ||
            throw(ArgumentError("standardisation scales must be finite and positive"))
        return new(shift, scale)
    end
end

function Standardisation(μ̃::AbstractVector, Σ̃::AbstractMatrix)
    size(Σ̃) == (length(μ̃), length(μ̃)) ||
        throw(DimensionMismatch("Σ̃ must be $(length(μ̃))×$(length(μ̃)); got $(size(Σ̃))"))
    return Standardisation(collect(Float64, μ̃), sqrt.(Float64.(diag(Σ̃))))
end

Base.length(s::Standardisation) = length(s.shift)

"""
    standardise_box(s::Standardisation, a, b) -> (a₀, b₀)

The ends of the standardised box, `(a .- μ̃) ./ σ̃` and `(b .- μ̃) ./ σ̃`.
Infinite ends stay infinite.
"""
standardise_box(s::Standardisation, a::AbstractVector, b::AbstractVector) =
    ((collect(Float64, a) .- s.shift) ./ s.scale,
     (collect(Float64, b) .- s.shift) ./ s.scale)

"""
    standardise_params(s::Standardisation, μ, Σ) -> (μ₀, Σ₀)

Map a location and scale matrix (or a mean and covariance) to the
standardised coordinates: `μ₀ = D̃⁻¹(μ − μ̃)`, `Σ₀ = D̃⁻¹ Σ D̃⁻¹`. Applied to
the target itself it gives `(0, R̃)`, with `R̃` the target correlation
matrix. Either argument may be `nothing`, which is passed through.
"""
standardise_params(s::Standardisation, μ, Σ) =
    (_std_location(s, μ), _std_scale(s, Σ))

"""
    unstandardise_params(s::Standardisation, μ₀, Σ₀) -> (μ, Σ)

Inverse of [`standardise_params`](@ref): `μ = μ̃ + D̃ μ₀`,
`Σ = D̃ Σ₀ D̃`.
"""
unstandardise_params(s::Standardisation, μ₀, Σ₀) =
    (_unstd_location(s, μ₀), _unstd_scale(s, Σ₀))

_std_location(::Standardisation, ::Nothing) = nothing
_std_location(s::Standardisation, μ::AbstractVector) =
    (collect(Float64, μ) .- s.shift) ./ s.scale
_std_scale(::Standardisation, ::Nothing) = nothing
_std_scale(s::Standardisation, Σ::AbstractMatrix) =
    _symmetrise(Matrix{Float64}(Σ) ./ (s.scale * s.scale'))

_unstd_location(::Standardisation, ::Nothing) = nothing
_unstd_location(s::Standardisation, μ₀::AbstractVector) =
    s.shift .+ s.scale .* collect(Float64, μ₀)
_unstd_scale(::Standardisation, ::Nothing) = nothing
_unstd_scale(s::Standardisation, Σ₀::AbstractMatrix) =
    _symmetrise(Matrix{Float64}(Σ₀) .* (s.scale * s.scale'))

_symmetrise(M::Matrix{Float64}) = 0.5 .* (M .+ M')

"""
    standardise(μ̃, Σ̃, a, b) -> (s, μ̃₀, Σ̃₀, a₀, b₀)

Standardise a moment-matching problem with target mean `μ̃`, target
covariance `Σ̃` and box `[a, b]`. Returns the [`Standardisation`](@ref)
`s`, the standardised target (`μ̃₀ = 0` and `Σ̃₀` the correlation matrix
of `Σ̃`, with unit diagonal) and the standardised box `[a₀, b₀]`.

`(μ, Σ)` solves the original problem exactly when
`standardise_params(s, μ, Σ)` solves the standardised one. The fits
[`fit_mvnormal`](@ref) and [`fit_mvt`](@ref) work this way, and compute
their loss on the standardised problem. To score a candidate `(μ, Σ)`
by that same loss, evaluate e.g. [`moment_loss`](@ref) on
`standardise_params(s, μ, Σ)` with target `(μ̃₀, Σ̃₀)` and box `[a₀, b₀]`.
"""
function standardise(μ̃::AbstractVector, Σ̃::AbstractMatrix,
                     a::AbstractVector, b::AbstractVector)
    s = Standardisation(μ̃, Σ̃)
    μ̃₀, Σ̃₀ = standardise_params(s, μ̃, Σ̃)
    μ̃₀ .= 0.0                       # exact, not merely round-off small
    for i in 1:length(s)
        Σ̃₀[i, i] = 1.0
    end
    a₀, b₀ = standardise_box(s, a, b)
    return s, μ̃₀, Σ̃₀, a₀, b₀
end

# Map a fit result (μ₀, Σ₀, info) on the standardised problem back to the
# original coordinates; `info` gains the standardisation used.
function _unstandardise_result(s::Standardisation, result)
    μ₀, Σ₀, info = result
    μ, Σ = unstandardise_params(s, μ₀, Matrix(Σ₀))
    return μ, Symmetric(Σ), merge(info, (; standardisation = s))
end
