module TruncatedDistributions

using Distributions
using HCubature
using LinearAlgebra
using PDMats
using Parameters
using Optim
using ADTypes: AutoForwardDiff
using NLSolversBase: only_fg!   # Optim 2 no longer re-exports only_fg!
import ForwardDiff   # loads the DifferentiationInterface backend used by AutoForwardDiff under Optim 2
using Combinatorics
using MvNormalCDF
using DistributionsFactories: truncated_locscale_params, InfeasibleMomentsError
import AdditionalDistributions
using Printf
using Random

import Distributions: insupport, pdf, logpdf, moment, params
import Base: size, length, show, rand
import Statistics: mean, cov, var, std, cor

export
    # core types
    TruncationRegion,
    BoxTruncationRegion,
    EllipticalTruncationRegion,
    TruncatedMvDistribution,
    TruncatedMvDistributionState,
    TruncatedMvDistributionSecondOrderState,
    BasicBoxTruncatedMvNormal,
    RecursiveMomentsBoxTruncatedMvNormal,
    TruncatedMvNormal,
    TruncatedMvT,

    # distribution queries
    intruncationregion,
    insupport,
    pdf,
    logpdf,
    rand,
    mean,
    cov,
    var,
    std,
    cor,
    params,
    moment,
    moments,
    tp,
    raw_moment,
    raw_moment_dict,
    raw_moment_from_indices,
    compute_tp,
    compute_mean,
    compute_cov,
    compute_moment,
    compute_moments,
    update_distribution!,
    outer_dist_from_state,

    # Kan–Robotti backend toggle
    set_kr_base_backend!,
    get_kr_base_backend,
    set_kr_base_rng!,
    get_kr_base_rng,
    set_kr_t_qmc_samples!,

    # high-dimensional Monte-Carlo moments
    mc_moments,
    set_moment_mc!,

    # moment-matching loss weight (γ)
    set_loss_gamma!,
    get_loss_gamma,

    # integration helper
    hcubature_inf,

    # parameter fitting — public front door
    fit,
    fit_mvnormal,
    fit_mvt,

    # standardisation of a moment-matching problem
    Standardisation,
    standardise,
    standardise_box,
    standardise_params,
    unstandardise_params,

    # parameter fitting — lower-level building blocks
    warm_start_diagonal,
    warm_start_diagonal_t,
    InfeasibleMomentsError,
    block_coord_descent,
    moment_loss_t,
    vector_moment_loss_t,
    moment_loss,
    vector_moment_loss,

    # explicit-gradient internals (advanced)
    vector_fg_true_loss,
    vector_fg_true_loss!,
    vector_grad_true_loss,
    grad_true_loss,
    TMomentPair,
    t_moment_matching_pair,
    grad_true_loss_t,
    vector_fg_true_loss_t,
    moment_grad_μ,
    moment_grad_V,
    make_param_vec_from_μ_Σ,
    make_μ_Σ_from_param_vec,
    make_param_vec_from_μ_U,
    n_from_param_size,

    # bundled examples (used by tests / benchmarks)
    get_example,
    get_num_examples,
    get_example_sizes,
    dist_from_example,

    # univariate tools — dynamic (ODE) moment matching
    dynamic_fit_locationscale,
    dynamic_fit_exponential,
    DynamicMomentMatch,
    solution

include("commonTypes.jl")
include("regions.jl")
include("hcubatureInf.jl")
include("commonOperations.jl")
include("commonCompute.jl")
include("univariate/distributionsPackageExtensions.jl")
include("multivariate/boxTruncatedMvNormalRecursiveMomentsState.jl")
include("multivariate/normal.jl")
include("multivariate/boxTruncatedMvNormalRecursiveMoments.jl")
include("multivariate/boxTruncatedMvTRecursiveMomentsState.jl")
include("multivariate/mvt.jl")
include("multivariate/examples.jl")
include("parameterMatching/lossMultivariateFit.jl")
include("parameterMatching/parameter_gradients_true_loss.jl")
include("parameterMatching/standardise.jl")
include("parameterMatching/warm_start.jl")
include("parameterMatching/block_coord_descent.jl")
include("parameterMatching/fit.jl")
include("parameterMatching/t_fit.jl")
include("parameterMatching/fit_distribution.jl")
include("tools/dynamic_moment_matching.jl")

end # module
