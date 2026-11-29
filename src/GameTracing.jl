"""
    GameTracing

Homotopy continuation for logit quantal response equilibria. `trace_endpoint` follows the
branch of a logit game from zero precision (infinite temperature), where the only equilibrium is the flat one,
up to a target precision with BifurcationKit's pseudo-arclength continuation (PALC), across folds. `logit_solve` and
its kin run on BifurcationKit (`BifurcationKitSettings`) or on PathFollowing (`PathFollowingSettings`).
Failures are values (`TraceFailure`, its cause a Moshi sum `TraceCause`), never exceptions.
"""
module GameTracing

export LogitGame,
    NormalFormGains,
    mixed_strategies,
    logit_count,
    logit_ranges,
    pass_workspace,
    gap_bound,
    LogitQREProfile,
    logit_solve,
    logit_solve_branch,
    logit_solve_lambda,
    logit_solve_lambda_batch,
    default_maxregret,
    EngineSettings,
    BifurcationKitSettings,
    PathFollowingSettings,
    CorrectorDistance,
    TraceCause,
    StopLimit,
    StuckReason,
    TraceStage,
    StalledCorrection,
    TraceStop,
    EngineRecord,
    TraceFailure,
    Traced,
    TraceResult,
    StepControl,
    CorrectorSettings,
    TraceGeometry,
    StepDistance,
    AveragedDistance,
    SummedDistance,
    FisherDistance,
    PrecisionTerm,
    TargetPrecisionTerm,
    LogPrecisionTerm,
    BorderedSolver,
    MatrixSolve,
    BorderingSolve,
    trace_endpoint,
    EqualRanges,
    EndpointPlan,
    EndpointStop,
    EndpointRecord,
    endpoint_record!!,
    traced_result,
    branch_projection

# Build an `EndpointPlan`'s accept from these: `PositivePrecision(AcceptAll())` is `trace_endpoint`'s default.
public PositivePrecision, AcceptAll

include("failure.jl")
include("storage.jl")
include("bordered.jl")
include("geometry.jl")
include("fisher.jl")
include("branch.jl")
include("normal_form.jl")
include("callbacks.jl")
include("trace.jl")
include("redraw.jl")
include("projection.jl")
include("logit_solve.jl")
include("path_following.jl")

end
