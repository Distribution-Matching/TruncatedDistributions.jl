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
    standardise_box(s::Standardisation, a, b) -> (aᶻ, bᶻ)

The ends `aᶻ = (a .- μ̃) ./ σ̃` and `bᶻ = (b .- μ̃) ./ σ̃` of the
standardised box `Aᶻ = [aᶻ, bᶻ]`, as in the paper. Infinite ends stay
infinite.
"""
standardise_box(s::Standardisation, a::AbstractVector, b::AbstractVector) =
    ((collect(Float64, a) .- s.shift) ./ s.scale,
     (collect(Float64, b) .- s.shift) ./ s.scale)

"""
    standardise_params(s::Standardisation, μ, Σ) -> (μᶻ, Σᶻ)

Map a location and scale matrix (or a mean and covariance) to the
standardised coordinates: `μᶻ = D̃⁻¹(μ − μ̃)`, `Σᶻ = D̃⁻¹ Σ D̃⁻¹`. Applied to
the target itself it gives `(0, R̃)`, with `R̃` the target correlation
matrix. Either argument may be `nothing`, which is passed through.
"""
standardise_params(s::Standardisation, μ, Σ) =
    (_std_location(s, μ), _std_scale(s, Σ))

"""
    unstandardise_params(s::Standardisation, μᶻ, Σᶻ) -> (μ, Σ)

Inverse of [`standardise_params`](@ref): `μ = μ̃ + D̃ μᶻ`,
`Σ = D̃ Σᶻ D̃`.
"""
unstandardise_params(s::Standardisation, μᶻ, Σᶻ) =
    (_unstd_location(s, μᶻ), _unstd_scale(s, Σᶻ))

_std_location(::Standardisation, ::Nothing) = nothing
_std_location(s::Standardisation, μ::AbstractVector) =
    (collect(Float64, μ) .- s.shift) ./ s.scale
_std_scale(::Standardisation, ::Nothing) = nothing
_std_scale(s::Standardisation, Σ::AbstractMatrix) =
    _symmetrise(Matrix{Float64}(Σ) ./ (s.scale * s.scale'))

_unstd_location(::Standardisation, ::Nothing) = nothing
_unstd_location(s::Standardisation, μᶻ::AbstractVector) =
    s.shift .+ s.scale .* collect(Float64, μᶻ)
_unstd_scale(::Standardisation, ::Nothing) = nothing
_unstd_scale(s::Standardisation, Σᶻ::AbstractMatrix) =
    _symmetrise(Matrix{Float64}(Σᶻ) .* (s.scale * s.scale'))

_symmetrise(M::Matrix{Float64}) = 0.5 .* (M .+ M')

"""
    standardise(μ̃, Σ̃, a, b) -> (s, μ̃ᶻ, R̃, aᶻ, bᶻ)

Standardise a moment-matching problem with target mean `μ̃`, target
covariance `Σ̃` and box `[a, b]`. Returns the [`Standardisation`](@ref)
`s`, the standardised target (`μ̃ᶻ = 0` and `R̃` the correlation matrix
of `Σ̃`, with unit diagonal) and the standardised box `Aᶻ = [aᶻ, bᶻ]`.

`(μ, Σ)` solves the original problem exactly when
`standardise_params(s, μ, Σ)` solves the standardised one. The fits
[`fit_mvnormal`](@ref) and [`fit_mvt`](@ref) work this way, and compute
their loss on the standardised problem. To score a candidate `(μ, Σ)`
by that same loss, evaluate e.g. [`moment_loss`](@ref) on
`standardise_params(s, μ, Σ)` with target `(μ̃ᶻ, R̃)` and box `[aᶻ, bᶻ]`.
"""
function standardise(μ̃::AbstractVector, Σ̃::AbstractMatrix,
                     a::AbstractVector, b::AbstractVector)
    s = Standardisation(μ̃, Σ̃)
    μ̃ᶻ, R̃ = standardise_params(s, μ̃, Σ̃)
    μ̃ᶻ .= 0.0                       # exact, not merely round-off small
    for i in 1:length(s)
        R̃[i, i] = 1.0
    end
    aᶻ, bᶻ = standardise_box(s, a, b)
    return s, μ̃ᶻ, R̃, aᶻ, bᶻ
end

# Map a fit result (μᶻ, Σᶻ, info) on the standardised problem back to the
# original coordinates; `info` gains the standardisation used.
function _unstandardise_result(s::Standardisation, result)
    μᶻ, Σᶻ, info = result
    μ, Σ = unstandardise_params(s, μᶻ, Matrix(Σᶻ))
    return μ, Symmetric(Σ), merge(info, (; standardisation = s))
end
