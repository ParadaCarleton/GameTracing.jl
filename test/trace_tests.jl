using BifurcationKit: BifurcationKit
using ErrorTypes: is_error, unwrap, unwrap_error
using LinearAlgebra: I, SingularException, lu
using Random: Random

@testset "trace reaches a fixed point of the logit map" begin
    result = trace_endpoint(
        LogitGame(GAME, TARGET_PRECISION),
        WIDTH,
        BifurcationKitSettings{Float32}(; max_steps = STEP_BUDGET),
    )
    @test !is_error(result)
    @test residual_norm(GAME, unwrap(result).logits, TARGET_PRECISION) < 1.0f-4
end

@testset "tangent and bordered solver choices reach the same unique equilibrium" begin
    game = LogitGame(GAME, TARGET_PRECISION)
    reference = unwrap(trace_endpoint(game, WIDTH, BifurcationKitSettings{Float32}(; max_steps = STEP_BUDGET))).logits
    for settings in (
            BifurcationKitSettings{Float32}(max_steps = STEP_BUDGET, tangent = BifurcationKit.Secant()),
            BifurcationKitSettings{Float32}(max_steps = STEP_BUDGET, bordered_solver = BorderingSolve, orientation_check = false),
            BifurcationKitSettings{Float32}(max_steps = STEP_BUDGET, step_control = nothing),
            BifurcationKitSettings{Float32}(
                max_steps = STEP_BUDGET,
                step_control = StepControl{Float32}(distance_limit = nothing),
                corrector = CorrectorSettings{Float32}(contraction_limit = nothing),
            ),
        )
        traced = trace_endpoint(game, WIDTH, settings)
        @test !is_error(traced)
        @test maximum(abs, unwrap(traced).logits .- reference) < 1.0f-3
    end
end

@testset "a spent step budget is a failure value" begin
    result = trace_endpoint(
        LogitGame(GAME, TARGET_PRECISION),
        WIDTH,
        BifurcationKitSettings{Float32}(max_steps = 1, max_step = 0.01f0),
    )
    @test is_error(result)
    failure = unwrap_error(result)
    @test failed_as(failure, TraceCause.NoConvergence, TraceCause.TraceStuck)
    # The step of the last accepted point lies within the step bounds, or is zero when none was accepted.
    (; steps) = failure.stop
    (; accepted_step) = failure.engine
    @test ifelse(steps > 0, 0 < accepted_step <= 0.01f0, iszero(accepted_step))
end

@testset "a refusing keep_going callback stops the trace" begin
    refuse_all(::AbstractVector, ::Real) = false
    result = trace_endpoint(
        LogitGame(GAME, TARGET_PRECISION),
        WIDTH,
        BifurcationKitSettings{Float32}(; max_steps = STEP_BUDGET);
        keep_going = refuse_all,
    )
    @test failed_as(unwrap_error(result), TraceCause.TraceStuck)
    @test unwrap_error(result).stop.precision < TARGET_PRECISION
    @test residual_norm(
        GAME,
        unwrap_error(result).stop.logits,
        unwrap_error(result).stop.precision,
    ) <
        1.0f-4
end

"""A `keep_going` callback that goes on only while the point it sees solves the game's map at its precision."""
struct OnTheBranch{P}
    pass::P
end

function (probe::OnTheBranch)(logits::AbstractVector, precision::Real)::Bool
    return residual_norm(probe.pass, logits, precision) <
        1.0f-4
end

"""A `keep_going` callback that stops the trace once its precision passes `limit`."""
struct StopPast{E <: Real}
    limit::E
end

(stop::StopPast)(::AbstractVector, precision::Real)::Bool = precision <
    stop.limit

@testset "a failure reports its tangent in logits" begin
    result = trace_endpoint(
        LogitGame(GAME, TARGET_PRECISION),
        WIDTH,
        BifurcationKitSettings{Float32}(; max_steps = STEP_BUDGET);
        keep_going = StopPast(0.75f0 * TARGET_PRECISION),
    )
    failure = unwrap_error(result)
    @test failed_as(failure, TraceCause.TraceStuck)
    (; logits, precision) = failure.stop
    (; logit_tangent, tangent_precision) = failure.engine
    # A step `h` along the branch's tangent leaves a residual of order h², far under h ‖dz‖.
    step = 1.0f-2
    moved = residual_norm(
        GAME,
        logits .+ step .* logit_tangent,
        precision + step * tangent_precision,
    )
    @test moved < step * maximum(abs, logit_tangent) / 10
end

@testset "callbacks see logits" begin
    result = trace_endpoint(
        LogitGame(GAME, TARGET_PRECISION),
        WIDTH,
        BifurcationKitSettings{Float32}(; max_steps = STEP_BUDGET);
        keep_going = OnTheBranch(GAME),
    )
    @test !is_error(result)
end

@testset "a non-finite game fails at the start" begin
    broken = LinearGainPass(Float32[NaN32 1; 1 0], Float32[0.5f0, -0.25f0])
    result = trace_endpoint(
        LogitGame(broken, TARGET_PRECISION),
        WIDTH,
        BifurcationKitSettings{Float32}(; max_steps = STEP_BUDGET);
        context = (; label = :broken),
    )
    @test failed_as(unwrap_error(result), TraceCause.NotFinite)
    @test unwrap_error(result).context.label == :broken
end

"""A pass on the contract before `pass!!`: it writes its outputs in place and returns `nothing`."""
struct InPlacePass{P}
    pass::P
end

GameTracing.logit_ranges(pass::InPlacePass)::Any = GameTracing.logit_ranges(pass.pass)
GameTracing.gap_bound(pass::InPlacePass)::Real = GameTracing.gap_bound(pass.pass)
GameTracing.pass_workspace(pass::InPlacePass, logits::AbstractVector)::Any = pass_workspace(pass.pass, logits)

function (pass::InPlacePass)(arguments::Any...)::Nothing
    pass.pass(arguments...)
    return nothing
end

@testset "a pass that returns nothing, as before pass!!, throws an ArgumentError that names what to return" begin
    settings = BifurcationKitSettings{Float32}(; max_steps = STEP_BUDGET)
    @test_throws "pass!! must return (gain, gain_slope, gain_precision_slope)" trace_endpoint(LogitGame(InPlacePass(GAME), TARGET_PRECISION), WIDTH, settings)
    gains = NormalFormGains(map(single_precision, LOGITNASH_GAMES.matching_pennies))
    game = LogitGame(InPlacePass(gains), TARGET_PRECISION)
    @test_throws "pass!! must return (work, gain, gain_slope, gain_precision_slope)" trace_endpoint(game, logit_count(gains), settings)
end

@testset "every state weight in (0, 1) traces, a one-logit game at the default settings included" begin
    for state_weight in (0.1f0, 0.5f0, 0.9f0), distance in instances(StepDistance)
        geometry = TraceGeometry{Float32}(; distance, state_weight, precision_term = TargetPrecisionTerm)
        # PALC's state weight is set by the precision's smallest weight over the trace, at the target.
        palc_state_weight = 1 - min(1, last(GameTracing.plain_weights(geometry, 1, 2.0f0))) / 2
        @test GameTracing.palc_geometry(geometry, FOLD_GAME, 1, 2.0f0).palc_state_weight == palc_state_weight
    end
    @test GameTracing.palc_geometry(TraceGeometry{Float32}(; precision_term = LogPrecisionTerm), FOLD_GAME, 1, 2.0f0).palc_state_weight ==
        1 - inv(3.0f0)^2 / 2
    for state_weight in (0.0f0, 1.0f0, -0.5f0, NaN32)
        @test_throws ArgumentError GameTracing.palc_geometry(TraceGeometry{Float32}(; state_weight), FOLD_GAME, 1, 2.0f0)
    end
    result = trace_endpoint(LogitGame(FOLD_GAME, 2.0f0), 1, BifurcationKitSettings{Float32}(; max_steps = STEP_BUDGET))
    @test !is_error(result)
    @test residual_norm(FOLD_GAME, unwrap(result).logits, 2.0f0) < 1.0f-3
end


@testset "BifurcationKit's smallest step is zero, so its halving ends only at a zero step" begin
    for element in (Float16, Float32, float(Int))
        settings = BifurcationKitSettings{element}(; max_steps = STEP_BUDGET)
        @test GameTracing.continuation_options(settings, one(element), 1, TARGET_PRECISION).dsmin ==
            zero(element)
    end
end

@testset "an orientation check without a determinant throws; the turn test runs with or without the check" begin
    @test_throws ArgumentError BifurcationKitSettings{Float32}(max_steps = STEP_BUDGET, bordered_solver = BorderingSolve)
    bordering = BifurcationKitSettings{Float32}(max_steps = STEP_BUDGET, bordered_solver = BorderingSolve, orientation_check = false)
    @test_throws ArgumentError GameTracing.palc_algorithm(bordering, LogitGame(GAME, TARGET_PRECISION), WIDTH; orientation_check = true)
    for (settings, check) in ((BifurcationKitSettings{Float32}(; max_steps = STEP_BUDGET), true), (bordering, false), (BifurcationKitSettings{Float32}(max_steps = STEP_BUDGET, orientation_check = false), false))
        algorithm = GameTracing.palc_algorithm(settings, LogitGame(GAME, TARGET_PRECISION), WIDTH)
        @test algorithm.orientation_check == check
        @test algorithm.step_control.max_turn == 1
    end
end

@testset "pass-through keywords and the corrector reach BifurcationKit $element" for element in (Float32, float(Int))
    default = GameTracing.palc_algorithm(BifurcationKitSettings{element}(; max_steps = STEP_BUDGET), LogitGame(GAME, TARGET_PRECISION), WIDTH)
    @test isnothing(default.corrector)
    free = BifurcationKit.FreeParameterNewton()
    settings = BifurcationKitSettings{element}(
        max_steps = STEP_BUDGET,
        palc_corrector = free,
        palc_options = (; _bothside = true),
        continuation_options = (; detect_loop = true),
    )
    algorithm = GameTracing.palc_algorithm(settings, LogitGame(GAME, TARGET_PRECISION), WIDTH; orientation_check = true)
    @test algorithm.corrector === free
    @test algorithm._bothside && algorithm.orientation_check
    options = GameTracing.continuation_options(settings, one(element), 50, TARGET_PRECISION)
    @test options.detect_loop
    @test (options.max_steps, options.p_min, options.p_max) == (50, 0, TARGET_PRECISION)
end

@testset "an option that names a keyword the trace sets itself throws ($element)" for element in (Float32, float(Int))
    for palc_options in ((; θ = one(element) / 4), (; orientation_check = false), (; dotθ = BifurcationKit.DotTheta()))
        settings = BifurcationKitSettings{element}(; max_steps = STEP_BUDGET, palc_options)
        @test_throws ArgumentError GameTracing.palc_algorithm(settings, LogitGame(GAME, TARGET_PRECISION), WIDTH)
    end
    for continuation_options in ((; p_max = one(element) / 2), (; max_steps = 3), (; newton_options = BifurcationKit.NewtonPar()))
        settings = BifurcationKitSettings{element}(; max_steps = STEP_BUDGET, continuation_options)
        @test_throws ArgumentError GameTracing.continuation_options(settings, one(element), 50, TARGET_PRECISION)
    end
end

@testset "a trace accepts a Float64 PALC state-weight override for $element" for element in (Float32, Float64)
    gains = LinearGainPass(element[0 1; 1 0], element[0.5, -0.25])
    settings = TraceSettings{element}(palc_options = (; θ = 0.25))
    traced = trace_endpoint(LogitGame(gains, element(2)), WIDTH, settings)
    @test !is_error(traced)
end

@testset "continuation options carry the settings and the trace's endpoint-only needs" begin
    rng = Random.Xoshiro(7)
    for _ in 1:20
        step_length = rand(rng, Float32)
        settings = BifurcationKitSettings{Float32}(
            max_step = 1 + rand(rng, Float32),
            aggressiveness = rand(rng, Float32),
            max_steps = rand(rng, 1:50),
            corrector = CorrectorSettings{Float32}(
                logit_tolerance = 1.0f-3 * rand(rng, Float32),
                newton_iterations = rand(rng, 1:20),
            ),
        )
        options = GameTracing.continuation_options(
            settings,
            step_length,
            settings.max_steps,
            TARGET_PRECISION,
        )
        @test (options.ds, options.dsmin, options.dsmax, options.a) ==
            (
            step_length,
            zero(settings.max_step),
            settings.max_step,
            settings.aggressiveness,
        )
        @test (options.p_min, options.p_max) == (0, TARGET_PRECISION)
        @test options.max_steps == settings.max_steps
        # Only the corrector's callback converges a corrector short of an exact root.
        @test options.newton_options.tol == 0
        @test options.newton_options.max_iterations == settings.corrector.newton_iterations
        @test !options.detect_fold
        @test options.detect_bifurcation == 0
        @test options.save_sol_every_step == 0
    end
end

@testset "the fused system reuses one workspace and matches a fresh evaluation" begin
    game = LogitGame(GAME, TARGET_PRECISION)
    point = Float32[0.3f0, -0.2f0, 0.6f0]
    workspace = GameTracing.BranchWorkspace(game, point)
    system = GameTracing.GameSystem(game, workspace)
    first_residual, first_jacobian = system(point, 0.5f0)
    second_residual, second_jacobian = system(point .+ 0.1f0, 0.5f0)
    @test first_residual === second_residual === workspace.residual
    @test first_jacobian === second_jacobian === workspace.jacobian
    residual, jacobian = system(point, 0.5f0)
    @test residual == branch_residual(game, point, 0.5f0)
    @test jacobian ==
        GameTracing.GameJacobian(game, GameTracing.BranchWorkspace(game, point))(
        point,
        0.5f0,
    )
    # A forward difference in each coordinate checks the Jacobian the pass formed in place.
    for (column, step) in pairs(Float32[1.0f-3, 1.0f-3, 1.0f-3])
        moved = copy(point)
        moved[column] += step
        slope = (
            branch_residual(game, moved, 0.5f0) .-
                branch_residual(game, point, 0.5f0)
        ) ./
            step
        @test maximum(abs, slope .- jacobian[:, column]) < 1.0f-2
    end
end

@testset "the trace starts at the gaps the flat logits face, where the system is regular" begin
    pass = ThresholdPass(6.0f0, 3.0f0)
    game = LogitGame(pass, 2.0f0)
    start = GameTracing.trace_start(game, zeros(Float32, 1), pass_workspace(pass, zeros(Float32, 1)))
    gains = evaluated(pass, zeros(Float32, 1), 1.0f0).precision_slope
    @test GameTracing.payoff_gaps(start) ≈ gains
    @test last(start) == 0
    residual, jacobian = GameTracing.GameSystem(
        game,
        GameTracing.BranchWorkspace(game, start),
    )(start, 0.0f0)
    @test maximum(abs, residual) <= 4 * eps(Float32) * maximum(abs, start)
    # At zero precision the gaps decouple from the logits: ∂F/∂w is the identity.
    @test jacobian[1, 1] == 1
    @test GameTracing.logits_at(start) == zeros(Float32, 1)
end

@testset "the gap system's Jacobian matches central differences where the gains move with the precision" begin
    pass = DampedGainPass(
        LinearGainPass(Float32[1 -2; 0.5f0 1], Float32[0.5f0, -0.25f0]),
        0.8f0,
    )
    game = LogitGame(pass, 3.0f0)
    for point in (
            Float32[0.4f0, -0.7f0, 0],
            Float32[0.3f0, -0.2f0, 0.6f0],
            Float32[-1.5f0, 2, 1],
        )
        _, jacobian = GameTracing.GameSystem(
            game,
            GameTracing.BranchWorkspace(game, point),
        )(point, last(point))
        for column in eachindex(point)
            step = 1.0f-2
            nudge = setindex!(zeros(Float32, length(point)), step, column)
            upper = branch_residual(game, point .+ nudge, last(point))
            lower = branch_residual(game, point .- nudge, last(point))
            # Truncation h² M₃ / 6 and rounding eps / h each stay under 1e-3 of the Jacobian's scale here.
            @test maximum(abs, (upper .- lower) ./ 2step .- jacobian[:, column]) <
                1.0f-3 * (1 + maximum(abs, jacobian))
        end
    end
    traced = unwrap(trace_endpoint(game, 2, BifurcationKitSettings{Float32}(; max_steps = STEP_BUDGET)))
    @test residual_norm(pass, traced.logits, 3.0f0) < 1.0f-4
end

@testset "the residual reuses one workspace and keeps each result past its next call" begin
    game = LogitGame(GAME, TARGET_PRECISION)
    point = Float32[0.3f0, -0.2f0, 0.6f0]
    workspace = GameTracing.BranchWorkspace(game, point)
    residual = GameTracing.GameResidual(game, workspace)
    first_residual = residual(point, 0.5f0)
    kept = copy(first_residual)
    second_residual = residual(point .+ 0.1f0, 0.5f0)
    @test first_residual == kept
    @test first_residual !== workspace.residual !== second_residual
    @test second_residual == workspace.residual
end

@testset "a Jacobian call leaves the residual the fused system returned" begin
    bifurcation_kit = GameTracing.BifurcationKit
    point = Float32[0.3f0, -0.2f0, 0.6f0]
    problem = GameTracing.branch_problem(
        LogitGame(GAME, TARGET_PRECISION),
        point,
        0.5f0,
        pass_workspace(GAME, GameTracing.payoff_gaps(point));
        record_from_solution = GameTracing.trace_record_point,
    )
    residual, _ = bifurcation_kit.residual_and_jacobian(problem, point, 0.5f0)
    kept = copy(residual)
    bifurcation_kit.jacobian(problem, point .+ 0.1f0, 0.5f0)
    @test residual == kept
end

@testset "a restart that cannot be solved ends its segment at the opening; an unexpected exception propagates" begin
    settings = BifurcationKitSettings{Float32}(; max_steps = STEP_BUDGET)
    game = LogitGame(GAME, TARGET_PRECISION)
    problem = GameTracing.branch_problem(
        game,
        zeros(Float32, WIDTH + 1),
        0.0f0,
        pass_workspace(GAME, zeros(Float32, WIDTH));
        record_from_solution = GameTracing.trace_record_point,
    )
    iterator = GameTracing.BifurcationKit.ContIterable(
        problem,
        GameTracing.palc_algorithm(settings, LogitGame(GAME, TARGET_PRECISION), WIDTH),
        GameTracing.continuation_options(
            settings,
            GameTracing.opening_step(game, settings.step_metric, settings.max_step),
            settings.max_steps,
            TARGET_PRECISION,
        );
        verbosity = 0,
    )
    opening = GameTracing.TraceProgress{Float32}(
        zeros(Float32, WIDTH),
        0.0f0,
        0,
        0.0f0,
        0.0f0,
        zeros(Float32, WIDTH),
        1.0f0,
        false,
    )
    degenerate = zeros(Float32, WIDTH + 1)
    # A swapped game that was non-finite at the swap point has no factorization (`ShiftedGame`).
    start = zeros(Float32, WIDTH + 1)
    thrown = GameTracing.segment_branch(iterator, start, nothing, degenerate, opening)
    @test thrown.progress == opening
    @test GameTracing.solver_blowup(thrown.exception)
    @test_throws DimensionMismatch GameTracing.guarded_restart(
        iterator,
        start,
        lu(Matrix{Float32}(I, WIDTH + 1, WIDTH + 1)),
        zeros(Float32, WIDTH + 3),
        opening,
    )
end

@testset "thrown_failure holds an expected failure and rethrows any other" begin
    @test GameTracing.thrown_failure(SingularException(2)) isa GameTracing.Thrown
    @test_throws ArgumentError try
        throw(ArgumentError("bad game"))
    catch exception
        GameTracing.thrown_failure(exception)
    end
end

@testset "ended_segment keeps the opening when a segment throws before accepting a point" begin
    settings = BifurcationKitSettings{Float32}(; max_steps = STEP_BUDGET)
    problem = GameTracing.branch_problem(
        LogitGame(GAME, TARGET_PRECISION),
        zeros(Float32, WIDTH + 1),
        0.0f0,
        pass_workspace(GAME, zeros(Float32, WIDTH));
        record_from_solution = GameTracing.trace_record_point,
    )
    iterator = GameTracing.BifurcationKit.ContIterable(
        problem,
        GameTracing.palc_algorithm(settings, LogitGame(GAME, TARGET_PRECISION), WIDTH),
        GameTracing.continuation_options(
            settings, GameTracing.opening_step(LogitGame(GAME, TARGET_PRECISION), settings.step_metric, settings.max_step), settings.max_steps, TARGET_PRECISION,
        );
        verbosity = 0,
    )
    state = GameTracing.opened_state(iterator, zeros(Float32, WIDTH + 1), Float32[0, 0, 1.0f-3])
    opening = GameTracing.TraceProgress{Float32}(
        zeros(Float32, WIDTH), 0.0f0, 0, 0.0f0, 0.0f0, zeros(Float32, WIDTH), 1.0f0, false,
    )
    ended = GameTracing.ended_segment(
        GameTracing.thrown_failure(SingularException(2)),
        BifurcationKit.ContResult(iterator, state),
        opening,
    )
    @test ended.progress == opening
    @test ended.exception isa SingularException
end

@testset "the turn test is on by default and off with turn_limit = nothing ($element)" for element in (Float32, widen(Float32))
    corrector, geometry = GameTracing.CorrectorSettings{element}(), GameTracing.TraceGeometry{element}()
    @test GameTracing.corrector_quality(StepControl{element}(), corrector, geometry, WIDTH).max_turn == one(element)
    @test isnothing(GameTracing.corrector_quality(StepControl{element}(turn_limit = nothing), corrector, geometry, WIDTH).max_turn)
end
