# Standardisation of a moment-matching problem (issue #7): the helpers,
# and the scale and shift equivariance of the fits that use them.

using LinearAlgebra

@testset "standardise — helpers" begin
    μ̃ = [0.47, -0.19, -0.12]
    Σ̃ = [0.54 0.16 0.11; 0.16 0.49 0.05; 0.11 0.05 0.65]
    a = [-1.0, -2.0, -1.5]; b = [2.0, 1.0, Inf]

    s, μ̃₀, Σ̃₀, a₀, b₀ = standardise(μ̃, Σ̃, a, b)
    σ̃ = sqrt.(diag(Σ̃))
    @test s isa Standardisation
    @test s.shift == μ̃ && s.scale ≈ σ̃
    @test μ̃₀ == zeros(3)
    @test diag(Σ̃₀) == ones(3)
    @test issymmetric(Σ̃₀)
    @test Σ̃₀ ≈ Σ̃ ./ (σ̃ * σ̃')                 # the target correlation matrix
    @test a₀ ≈ (a .- μ̃) ./ σ̃
    @test b₀[1:2] ≈ (b[1:2] .- μ̃[1:2]) ./ σ̃[1:2]
    @test b₀[3] == Inf                          # infinite ends stay infinite
    @test standardise_box(s, a, b) == (a₀, b₀)

    # Round trip of a location and scale matrix.
    μ = [0.5, 0.0, -0.3]; Σ = [1.0 0.5 0.3; 0.5 1.0 0.2; 0.3 0.2 1.0]
    μ₀, Σ₀ = standardise_params(s, μ, Σ)
    @test μ₀ ≈ (μ .- μ̃) ./ σ̃
    @test Σ₀ ≈ Diagonal(1 ./ σ̃) * Σ * Diagonal(1 ./ σ̃)
    μ′, Σ′ = unstandardise_params(s, μ₀, Σ₀)
    @test μ′ ≈ μ && Σ′ ≈ Σ
    @test issymmetric(Σ′)
    # `nothing` passes through, for an optional user start.
    @test standardise_params(s, nothing, Σ)[1] === nothing
    @test standardise_params(s, μ, nothing)[2] === nothing

    @test_throws ArgumentError Standardisation([0.0], [0.0])
    @test_throws DimensionMismatch Standardisation([0.0, 1.0], [1.0;;])
end

@testset "standardise — truncated moments transform like the parameters" begin
    set_kr_base_backend!(:mvnormalcdf)
    μ = [0.5, 0.0]; Σ = [1.0 0.4; 0.4 2.0]
    a = [-1.0, -2.0]; b = [2.0, Inf]
    d = TruncatedMvNormal(μ, Σ, a, b)
    μA, ΣA = collect(mean(d)), Matrix(cov(d))
    s, _, _, a₀, b₀ = standardise(μA, ΣA, a, b)
    μ₀, Σ₀ = standardise_params(s, μ, Σ)
    d₀ = TruncatedMvNormal(μ₀, Σ₀, a₀, b₀)
    # The standardised law's truncated moments are the standardised target.
    @test mean(d₀) ≈ zeros(2) atol = 1e-4
    @test Matrix(cov(d₀)) ≈ ΣA ./ (sqrt.(diag(ΣA)) * sqrt.(diag(ΣA))') atol = 1e-4
end

@testset "fits are equivariant under shifts and rescalings of the axes" begin
    a = [-1.0, -2.0, -1.5]; b = [2.0, 1.0, Inf]
    μ̃ = [0.47, -0.19, -0.12]
    Σ̃ = [0.54 0.16 0.11; 0.16 0.49 0.05; 0.11 0.05 0.65]
    c = [10.0, -3.0, 0.5]; k = [100.0, 0.01, 2.0]     # x ↦ c + k .* x
    K = Diagonal(k)
    args2 = (c .+ k .* μ̃, K * Σ̃ * K, c .+ k .* a, c .+ k .* b)

    μ1, Σ1, i1 = fit_mvnormal(μ̃, Σ̃, a, b; ftarget = 1e-8, seed = 1)
    μ2, Σ2, i2 = fit_mvnormal(args2...; ftarget = 1e-8, seed = 1)
    @test i2.loss ≈ i1.loss rtol = 1e-6
    @test (μ2 .- c) ./ k ≈ μ1 atol = 1e-10
    @test K \ Matrix(Σ2) / K ≈ Matrix(Σ1) atol = 1e-10
    @test i1.standardisation isa Standardisation
    # info.loss is the loss of the standardised problem.
    s, μ̃₀, Σ̃₀, a₀, b₀ = standardise(μ̃, Σ̃, a, b)
    μ₀, Σ₀ = standardise_params(s, μ1, Matrix(Σ1))
    set_kr_base_rng!(TruncatedDistributions.MersenneTwister(1))
    L = vector_moment_loss(make_param_vec_from_μ_Σ(μ₀, Σ₀), a₀, b₀, μ̃₀, Σ̃₀)
    @test L < 1e-7

    t1 = fit_mvt(5, μ̃, Σ̃, a, b; ftarget = 1e-6, seed = 1)
    t2 = fit_mvt(5, args2...; ftarget = 1e-6, seed = 1)
    @test t2[3].loss ≈ t1[3].loss rtol = 1e-6
    @test (t2[1] .- c) ./ k ≈ t1[1] atol = 1e-10
    @test K \ Matrix(t2[2]) / K ≈ Matrix(t1[2]) atol = 1e-10

    # A user start is mapped to the standardised coordinates as well.
    μs, Σs, is = fit_mvnormal(args2...; ftarget = 1e-8, seed = 1,
                              μ_init = c .+ k .* μ1, Σ_init = K * Matrix(Σ1) * K)
    @test is.loss < 1e-8
    @test is.iterations ≤ 2
end
