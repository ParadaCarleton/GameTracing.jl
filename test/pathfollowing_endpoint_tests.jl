using ErrorTypes: is_error, unwrap, unwrap_error
using KernelAbstractions: KernelAbstractions, @groupsize, @index, @kernel, @localmem
using PathFollowing: PathFollowing, GroupLU, GroupMemory, GroupVector, LoneLane, group_array, reset_memory!
using Random: Xoshiro
using StaticArrays: SMatrix, SVector

"""
The passes of games.jl that both engines trace in `element`: `(; name, pass, width, target)`. Every pass shape the
protocol allows: in-place passes, a pass with work arrays (`NormalFormGains`, `CountingPass`), vector and tuple
`logit_ranges`, players of three strategies, gains that move with the precision, and a branch that folds.
"""
function endpoint_cases(element::Type{<:Real})::Vector{NamedTuple}
    linear = LinearGainPass(element[0 1; 1 0], element[1 // 2, -1 // 4])
    rng = Xoshiro(29)
    random_passes = [(; name = Symbol(:normal_form_pass_, players), pass = NormalFormPass(map(table -> element.(table), random_payoffs(rng, players))), width = players, target = element(4)) for players in 2:5]
    three_by_three = NormalFormGains(ntuple(_ -> element.(3 .* randn(rng, 3, 3)), 2))
    return [
        (; name = :linear, pass = linear, width = 2, target = element(2)),
        # Past a fold at precision about 1.41 (fold_tests.jl).
        (; name = :fold, pass = ThresholdPass(element(6), element(3)), width = 1, target = element(2)),
        (; name = :damped, pass = DampedGainPass(linear, element(1 // 2)), width = 2, target = element(2)),
        (; name = :precision_gain, pass = PrecisionGainPass(), width = 1, target = element(3)),
        (; name = :window_noise, pass = WindowNoisePass(linear, element(1 // 10), element(1 // 1000)), width = 2, target = element(2)),
        random_passes...,
        (; name = :three_prisoners, pass = NormalFormGains(map(table -> element.(table), LOGITNASH_GAMES.three_prisoners)), width = 3, target = element(4)),
        (; name = :three_by_three, pass = three_by_three, width = 4, target = element(4)),
        (; name = :counting, pass = CountingPass(NormalFormGains(map(table -> element.(table), LOGITNASH_GAMES.stag_hunt)), Ref(0)), width = 2, target = element(2)),
    ]
end

@testset "both engines' trace_endpoint land on one root of every test pass, within their correctors' settle bounds ($element)" for element in (Float32, widen(Float32))
    bifurcation_kit, path_following = BifurcationKitSettings{element}(; max_steps = STEP_BUDGET), PathFollowingSettings{element}(; max_steps = STEP_BUDGET)
    for (; name, pass, width, target) in endpoint_cases(element)
        reference, traced = (trace_endpoint(LogitGame(pass, target), width, settings) for settings in (bifurcation_kit, path_following))
        @test !is_error(reference) && !is_error(traced)
        (is_error(reference) || is_error(traced)) && continue
        reference_logits, logits = unwrap(reference).logits, unwrap(traced).logits
        # Each endpoint lies within its corrector's settle bound of the root, to first order.
        bound = settle_bound(bifurcation_kit.corrector, reference_logits) + settle_bound(path_following.distance, pass, logits)
        agree = maximum(abs, logits .- reference_logits) <= bound
        agree || @info "the engines' endpoints differ" name reference_logits logits bound
        @test agree
        @test unwrap(traced).logit_accuracy <= settle_bound(path_following.distance, pass, logits)
        @test unwrap(traced).steps > 0
    end
end

@testset "a PathFollowing trace builds its game's pass work once ($element)" for element in (Float32, widen(Float32))
    builds = Ref(0)
    stag_hunt = CountingPass(NormalFormGains(map(table -> element.(table), LOGITNASH_GAMES.stag_hunt)), builds)
    @test unwrap(trace_endpoint(LogitGame(stag_hunt, element(2)), 2, PathFollowingSettings{element}(; max_steps = STEP_BUDGET))) isa Traced
    @test builds[] == 1
end

"""A `keep_going` that records each precision it sees and stops past `limit`."""
struct RecordedStop{E <: Real}
    limit::E
    precisions::Vector{E}
end

function (stop::RecordedStop)(::AbstractVector, precision::Real)::Bool
    push!(stop.precisions, precision)
    return precision < stop.limit
end

"""An `accept_corrected` that records each `converged` flag it sees and refuses every point past `level`."""
struct RecordedRefusal{E <: Real}
    level::E
    flags::Vector{Bool}
end

function (refusal::RecordedRefusal)(::AbstractVector, precision::Real, converged::Bool)::Bool
    push!(refusal.flags, converged)
    return precision <= refusal.level
end

@testset "both engines fail alike: cause and shared context fields ($element)" for element in (Float32, widen(Float32))
    linear = LinearGainPass(element[0 1; 1 0], element[1 // 2, -1 // 4])
    target = element(2)
    for engine in (BifurcationKitSettings, PathFollowingSettings)
        settings = engine{element}(; max_steps = STEP_BUDGET, max_step = element(1 // 20))
        # A non-finite start, with the caller's context beside the flat start.
        broken = LinearGainPass(element[NaN32 1; 1 0], element[1 // 2, -1 // 4])
        start = unwrap_error(trace_endpoint(LogitGame(broken, target), 2, settings; context = (; label = :broken)))
        @test (start.cause, start.context.label, start.stop.logits, start.stop.precision) == (TraceCause.NotFinite{element}(GameTracing.AtStart), :broken, zeros(element, 2), 0)
        # A zero target takes no step.
        flat = unwrap(trace_endpoint(LogitGame(linear, zero(element)), 2, settings))
        @test (flat.logits, flat.steps, flat.logit_accuracy) == (zeros(element, 2), 0, 0)
        # A spent step budget.
        budget = unwrap_error(trace_endpoint(LogitGame(linear, target), 2, engine{element}(; max_step = element(1 // 100), max_steps = 3)))
        @test failed_as(budget, TraceCause.NoConvergence)
        @test 0 < budget.stop.precision < target
        # A refusing `keep_going` stops the trace on the branch, short of the target.
        stopped = unwrap_error(trace_endpoint(LogitGame(linear, target), 2, settings; keep_going = RecordedStop(target / 2, element[])))
        @test failed_as(stopped, TraceCause.TraceStuck)
        (; logits, gaps, precision, steps, step_length) = stopped.stop
        @test 0 < precision < target && steps > 0 && step_length > 0
        @test logits ≈ precision .* gaps
        @test residual_norm(linear, logits, precision) < 1.0f-4
        # Refusing every corrector past a level stops the trace there. Float32 reaches its resolution first; Float64
        # reaches Gambit's minimum step, and without it halves on to its resolution through more refusals.
        refusal, unfloored = RecordedRefusal(target / 4, Bool[]), RecordedRefusal(target / 4, Bool[])
        refused = unwrap_error(trace_endpoint(LogitGame(linear, target), 2, settings; accept_corrected = refusal))
        @test refused.cause == TraceCause.TraceStuck{element}(element == Float32 ? GameTracing.UnresolvedStep : GameTracing.BelowMinStep)
        @test refused.stop.precision <= target / 4
        resolution = unwrap_error(trace_endpoint(LogitGame(linear, target), 2, engine{element}(; max_steps = STEP_BUDGET, max_step = element(1 // 20), min_step = 0); accept_corrected = unfloored))
        @test resolution.cause == TraceCause.TraceStuck{element}(GameTracing.UnresolvedStep)
        @test element == Float32 ? length(refusal.flags) == length(unfloored.flags) : length(refusal.flags) < length(unfloored.flags)
        # A game non-finite past a precision stops short of it; one non-finite at every positive precision, at the start.
        for poison in (one(element), zero(element))
            poisoned = unwrap_error(trace_endpoint(LogitGame(PoisonedPass(linear, poison), target), 2, settings))
            @test failed_as(poisoned, TraceCause.TraceStuck)
            @test poisoned.stop.precision <= poison
        end
        # A caller's exception and a pass without a gap bound propagate.
        @test_throws ArgumentError trace_endpoint(LogitGame(ThrowingPass(linear), target), 2, settings)
        @test_throws r"define GameTracing\.gap_bound" trace_endpoint(LogitGame(UnboundedPass(linear), target), 2, settings)
    end
end

@testset "PathFollowing's trace_endpoint runs keep_going and accept_corrected at each point ($element)" for element in (Float32, widen(Float32))
    linear = LinearGainPass(element[0 1; 1 0], element[1 // 2, -1 // 4])
    target = element(2)
    settings = PathFollowingSettings{element}(; max_steps = STEP_BUDGET)
    # Every accepted point, the endpoint included, rising to it; a `false` at the endpoint lands.
    stop = RecordedStop(target, element[])
    traced = unwrap(trace_endpoint(LogitGame(linear, target), 2, settings; keep_going = stop))
    @test length(stop.precisions) == traced.steps
    @test issorted(stop.precisions) && last(stop.precisions) == target && first(stop.precisions) > 0
    # Only converged points reach `accept_corrected`, and a refusal past a level shrinks the step. Float32 reaches its
    # resolution first, near 1e-6 at λ = 1/2; Float64 reaches Gambit's minimum.
    refusal = RecordedRefusal(target / 4, Bool[])
    refused = unwrap_error(trace_endpoint(LogitGame(linear, target), 2, settings; accept_corrected = refusal))
    @test all(refusal.flags) && !isempty(refusal.flags)
    @test refused.engine.failure.last_refusal == PathFollowing.AcceptRefused
    @test refused.cause == TraceCause.TraceStuck{element}(element == Float32 ? GameTracing.UnresolvedStep : GameTracing.BelowMinStep)
    # A non-finite Jacobian at a finite start fails there as `NotFinite`; BifurcationKit's fails `Singular` or `TraceStuck`.
    nan_slope = unwrap_error(trace_endpoint(LogitGame(NaNSlopePass(linear, 0), target), 2, settings; context = (; label = :slope)))
    @test (nan_slope.cause, nan_slope.context.label) == (TraceCause.NotFinite{element}(GameTracing.AtStart), :slope)
    @test (nan_slope.stop.precision, nan_slope.stop.logits, nan_slope.stop.steps) == (0, zeros(element, 2), 0)
end

@testset "PathFollowing's trace_endpoint throws on a redraw; NoRedraw passes ($element)" for element in (Float32, widen(Float32))
    game = LogitGame(LinearGainPass(element[0 1; 1 0], element[1 // 2, -1 // 4]), element(2))
    settings = PathFollowingSettings{element}(; max_steps = STEP_BUDGET)
    @test_throws r"BifurcationKitSettings to redraw" trace_endpoint(game, 2, settings; redraw = SwapAt(game, one(element)))
    @test !is_error(trace_endpoint(game, 2, settings; redraw = GameTracing.NoRedraw()))
end

"""`pass`'s game under a type with a gap bound and no `logit_ranges`."""
struct RangelessGains{P}
    pass::P
end

(wrapper::RangelessGains)(arguments::Any...)::Tuple = wrapper.pass(arguments...)
GameTracing.gap_bound(wrapper::RangelessGains)::Real = GameTracing.gap_bound(wrapper.pass)

"""`pass`'s game of two logits under a type whose one logit range leaves the second logit out."""
struct MisrangedGains{P}
    pass::P
end

(wrapper::MisrangedGains)(arguments::Any...)::Tuple = wrapper.pass(arguments...)
GameTracing.gap_bound(wrapper::MisrangedGains)::Real = GameTracing.gap_bound(wrapper.pass)
GameTracing.logit_ranges(::MisrangedGains)::Tuple{UnitRange{Int}} = (1:1,)

"""`pass`'s game of `width` logits under a type that gives them all to one player."""
struct PooledGains{P}
    pass::P
    width::Int
end

(wrapper::PooledGains)(arguments::Any...)::Tuple = wrapper.pass(arguments...)
GameTracing.gap_bound(wrapper::PooledGains)::Real = GameTracing.gap_bound(wrapper.pass)
GameTracing.logit_ranges(wrapper::PooledGains)::Tuple{UnitRange{Int}} = (1:(wrapper.width),)

@testset "a pass without logit_ranges cannot trace on PathFollowing, as every corrector measure reads them ($element)" for element in (Float32, widen(Float32))
    linear = LinearGainPass(element[0 1; 1 0], element[1 // 2, -1 // 4])
    plain = PathFollowingSettings{element}(; max_steps = STEP_BUDGET, step_metric = TraceGeometry{element}(; distance = SummedDistance))
    @test_throws MethodError trace_endpoint(LogitGame(RangelessGains(linear), element(2)), 2, plain)
    # The default Fisher metric reads the ranges too, and the corrector checks that they tile the logits.
    @test_throws MethodError trace_endpoint(LogitGame(RangelessGains(linear), element(2)), 2, PathFollowingSettings{element}(; max_steps = STEP_BUDGET))
    @test_throws r"do not tile" trace_endpoint(LogitGame(MisrangedGains(linear), element(2)), 2, PathFollowingSettings{element}(; max_steps = STEP_BUDGET))
end

"""PathFollowing's endpoint check (`round_record`) of `game` at the point `[gaps; target]`, from a started tracer."""
function landed_at(game::LogitGame, gaps::AbstractVector{E}, settings::PathFollowingSettings{E})::TraceResult{E} where {E <: Real}
    problem = GameTracing.path_problem(game.pass!!, zero(gaps))
    tracer = unwrap(GameTracing.path_init(problem, settings, GameTracing.PositivePrecision(GameTracing.AcceptAll())))
    tracer.point .= [gaps; E(game.target_precision)]
    plan = EndpointPlan(settings, game.pass!!, problem.start, GameTracing.PositivePrecision(GameTracing.AcceptAll()))
    # The point lies on the bound, so the trace makes the pinned correction alone.
    bound = PathFollowing.Bound(length(tracer.point), E(game.target_precision))
    tracer, round = PathFollowing.trace!!(nothing, tracer, bound, settings.max_steps, GameTracing.StepWatch(GameTracing.AcceptAll(), GameTracing.QuietSteps()); pins = true)
    record = GameTracing.round_record(nothing, tracer, round, plan)
    return traced_result(record, tracer.point, tracer.work.iterate, (; label = :landed))
end

@testset "the PathFollowing endpoint passes one more pinned Newton correction, or the trace fails ($element)" for element in (Float32, widen(Float32))
    settings = PathFollowingSettings{element}(; max_steps = STEP_BUDGET)
    tolerance = settings.distance.tolerance
    # Under its onset the noise is off: the gain is `level`, the root `w = level`, and `δ / λ` off it a correction `δ`.
    # At logit 1/2 the profile moves about 0.72 δ in Gambit's norm, so δ = tolerance settles and δ = 4 tolerance does not.
    flat = LogitGame(NoisyFlatPass(element(1 // 2), element(1.0f-7), element(10), UInt(1)), one(element))
    settled = unwrap(landed_at(flat, element[1 // 2 + tolerance], settings))
    @test settled.logits == element[1 // 2 + tolerance]
    # The accuracy is Gambit's norm of the correction, about 0.72 δ at logit 1/2.
    @test isapprox(settled.logit_accuracy, flat_gambit(tolerance); atol = 4 * eps(element))
    unsettled = unwrap_error(landed_at(flat, element[1 // 2 + 4 * tolerance], settings))
    @test (failed_as(unsettled, TraceCause.PrecisionExhausted), unsettled.cause.stage, unsettled.context.label) == (true, GameTracing.AtEndpoint, :landed)
    @test unsettled.cause.stall.precision == unsettled.cause.stall.pin == last(unsettled.cause.stall.iterate) == 1
    @test unsettled.cause.stall.iterate[1] ≈ 1 // 2
    @test unsettled.stop.gaps == element[1 // 2 + 4 * tolerance]
    @test isapprox(unsettled.cause.stall.correction, flat_gambit(4 * tolerance); atol = 4 * eps(element))
    # A strategy off the support moves almost no probability for a large logit move. `G = 10` puts the root at `w = 10`,
    # logit 100 at λ = 10, so a point at logit 90 corrects the reference's log probability by 10: both tests refuse it.
    saturated = LogitGame(LinearGainPass(zeros(element, 1, 1), element[10]), element(10))
    far = unwrap_error(landed_at(saturated, element[9], settings))
    @test (failed_as(far, TraceCause.PrecisionExhausted), far.cause.stage) == (true, GameTracing.AtEndpoint)
    @test isapprox(far.cause.stall.correction, 10; rtol = 4 * eps(element))
    # A loose endpoint passes it only beside a loose settle test in Gambit's norm.
    loose_distance = CorrectorDistance{element}(; tolerance = 20, target_correction = nothing)
    loose = PathFollowingSettings{element}(; max_steps = STEP_BUDGET, distance = loose_distance, endpoint_tolerance = 20, split_check = nothing)
    @test (loose.endpoint_tolerance, loose.endpoint_ulps) == (element(20), 16)
    @test isapprox(unwrap(landed_at(saturated, element[9], loose)).logit_accuracy, 10; rtol = 4 * eps(element))
    # `G = logistic(z) + b` has Jacobian `1 - λ/4` at `w = 0`, singular at λ = 4. With `b = -1/2`, `w = 0` is an exact
    # root there and needs no correction; with `b = 0` it is no root, and Newton's method has no step.
    exact = unwrap(landed_at(LogitGame(LinearGainPass(ones(element, 1, 1), element[-1 // 2]), element(4)), zeros(element, 1), settings))
    @test (exact.logits, exact.steps, exact.logit_accuracy) == (zeros(element, 1), 0, 0)
    singular = unwrap_error(landed_at(LogitGame(LinearGainPass(ones(element, 1, 1), zeros(element, 1)), element(4)), zeros(element, 1), settings))
    @test singular.cause == TraceCause.Singular{element}(GameTracing.AtEndpoint)
    # A Jacobian non-finite only at the target fails `NotFinite`; LAPACK would throw on it.
    late_nan = LogitGame(NaNSlopePass(LinearGainPass(ones(element, 1, 1), zeros(element, 1)), 1), element(2))
    not_finite = unwrap_error(landed_at(late_nan, element[1 // 2], settings))
    @test (not_finite.cause, not_finite.context.label) == (TraceCause.NotFinite{element}(GameTracing.AtEndpoint), :landed)
    # At an exact root as well: `G = 1/2` has its root at `w = 1/2`.
    exact_nan = LogitGame(NaNSlopePass(LinearGainPass(zeros(element, 1, 1), element[1 // 2]), 1), element(2))
    @test unwrap_error(landed_at(exact_nan, element[1 // 2], settings)).cause == TraceCause.NotFinite{element}(GameTracing.AtEndpoint)
end

@testset "BifurcationKit's endpoint check fails NotFinite on a non-finite Jacobian ($element)" for element in (Float32, widen(Float32))
    # `G = 1/2` puts the root at `w = 1/2`; the check at `w = 1/4` needs a correction, and so the Jacobian.
    constant = LinearGainPass(zeros(element, 1, 1), element[1 // 2])
    progress(gap::Real) = GameTracing.TraceProgress(element[gap], element(2), 3, zero(element), element(2), zeros(element, 1), one(element), false)
    outcome = (; unresolved = false, below_min_step = false, step_length = one(element), accepted_step = one(element), logit_accuracy = zero(element), exception = nothing)
    work = GameTracing.pass_workspace(constant, zeros(element, 1))
    corrector = BifurcationKitSettings{element}(; max_steps = STEP_BUDGET).corrector
    late_nan = LogitGame(NaNSlopePass(constant, 1), element(2))
    failure = unwrap_error(GameTracing.verified_endpoint(progress(1 // 4), outcome, late_nan, work, corrector, (; label = :bk)))
    @test (failure.cause, failure.stop.steps, failure.context.label) == (TraceCause.NotFinite{element}(GameTracing.AtEndpoint), 3, :bk)
    @test unwrap_error(GameTracing.verified_endpoint(progress(1 // 2), outcome, late_nan, work, corrector, (;))).cause ==
        TraceCause.NotFinite{element}(GameTracing.AtEndpoint)
    # Under `from` the slope stays finite, and a point near the root passes.
    finite = LogitGame(NaNSlopePass(constant, 3), element(2))
    near = unwrap(GameTracing.verified_endpoint(progress(1 // 2 + 1 // 2^20), outcome, finite, work, corrector, (;)))
    # The correction moves the gap by 2⁻²⁰, the logit at λ = 2 by twice that: its Gambit's norm is the accuracy.
    accuracy = GameTracing.log_probability_change(element[1 // 2 + 1 // 2^20, 2], element[1 // 2, 2], (1:1,))
    @test near.steps == 3 && isapprox(near.logit_accuracy, accuracy; rtol = sqrt(eps(element)))
end

"""Zero logits of `width` in a new one-lane group memory of `floats` entries of `E` (`LoneLane`)."""
function group_flat(::Type{E}, width::Integer, floats::Integer)::GroupVector{E} where {E <: Real}
    memory = reset_memory!(GroupMemory(zeros(E, floats), zeros(Int, 1), 1, 1, LoneLane()))
    return fill!(group_array(memory, E, (width,)), zero(E))
end

"""The `EndpointPlan` of `settings` for traces of `width` logits of `pass`, every corrected point accepted."""
function accepting_plan(settings::PathFollowingSettings{E}, pass::Any, width::Integer)::EndpointPlan where {E <: Real}
    return EndpointPlan(settings, pass, zeros(E, width + 1), GameTracing.PositivePrecision(GameTracing.AcceptAll()))
end

@testset "PositivePrecision and AcceptAll are public, so a caller builds an EndpointPlan's accept from them" begin
    @test Base.ispublic(GameTracing, :PositivePrecision) && Base.ispublic(GameTracing, :AcceptAll)
end

@testset "an endpoint plan's type follows from its settings' type, up to the step metric's distance ($element)" for element in (Float32, widen(Float32))
    switched_off = (;
        target_contraction = nothing, target_turn = nothing, orientation_check = nothing, split_check = nothing, max_refusals = 50,
        distance = CorrectorDistance{element}(; target_correction = nothing),
    )
    for overrides in ((;), switched_off), (; pass) in endpoint_cases(element)
        settings = PathFollowingSettings{element}(; max_steps = STEP_BUDGET, overrides...)
        # One concrete plan per metric type, Fisher or fixed weights: `engine_endpoint`'s call splits, so it boxes nothing.
        plans = Base.uniontypes(Base.infer_return_type(accepting_plan, Tuple{typeof(settings), typeof(pass), Int}))
        @test length(plans) <= 2 && all(isconcretetype, plans)
    end
end

"""`endpoint_record!!` of `game` from `flat` under `plan`, as the `TraceResult` of `trace_endpoint` (`traced_result`)."""
function recorded_result(game::LogitGame, flat::AbstractVector{E}, plan::EndpointPlan)::TraceResult{E} where {E <: Real}
    point, iterate, record = endpoint_record!!(game, flat, plan)
    return traced_result(record, collect(point), collect(iterate), (;))
end

"""`pass` for a trace in group memory: itself where it runs on group arrays (`LinearGainPass`), else on the host (`HostedPass`)."""
group_pass(pass::LinearGainPass)::LinearGainPass = pass
group_pass(pass::Any)::HostedPass = HostedPass(pass)

"""`pass` on static arrays: a kernel's arguments are plain bits."""
function static_pass(pass::LinearGainPass)::LinearGainPass
    width = length(pass.stand_alone)
    return LinearGainPass(SMatrix{width, width}(pass.interaction), SVector{width}(pass.stand_alone))
end

static_pass(pass::ThresholdPass)::ThresholdPass = pass

@testset "trace_start in group memory keeps only the start taken, and it equals the Vector start ($element)" for element in (Float32, widen(Float32))
    for (; pass, width) in endpoint_cases(element)
        hosted = group_pass(pass)
        flat = group_flat(element, width, 2048)
        work = GameTracing.pass_workspace(hosted, flat)
        taken = flat.memory.cursor[1]
        start = GameTracing.trace_start(LogitGame(hosted, one(element)), flat, work)
        @test (Int(start.handle.offset), flat.memory.cursor[1]) == (taken, taken + width + 1)
        @test collect(start) == GameTracing.trace_start(LogitGame(pass, one(element)), zeros(element, width), GameTracing.pass_workspace(pass, zeros(element, width)))
    end
end

@testset "endpoint_record!! traces as trace_endpoint on Vector storage, and within the settle bound in group memory ($element)" for element in (Float32, widen(Float32))
    plain = PathFollowingSettings{element}(; max_steps = STEP_BUDGET)
    grouped = PathFollowingSettings{element}(; max_steps = STEP_BUDGET, linear_solver = GroupLU())
    wide = (; name = :wide_linear, pass = random_linear_pass(Xoshiro(15), 15, element), width = 15, target = element(4))
    for (; name, pass, width, target) in [endpoint_cases(element); wide]
        reference = unwrap(trace_endpoint(LogitGame(pass, target), width, plain))
        vector = unwrap(recorded_result(LogitGame(pass, target), zeros(element, width), accepting_plan(plain, pass, width)))
        @test (vector.logits, vector.steps, vector.logit_accuracy) == (reference.logits, reference.steps, reference.logit_accuracy)
        hosted = group_pass(pass)
        grouped_result = recorded_result(LogitGame(hosted, target), group_flat(element, width, 2048), accepting_plan(grouped, hosted, width))
        @test !is_error(grouped_result)
        is_error(grouped_result) && continue
        difference = maximum(abs, unwrap(grouped_result).logits .- reference.logits)
        within = difference <= settle_bound(plain.distance, pass, reference.logits)
        within || @info "group memory moved the endpoint" name difference
        @test within
    end
end

@testset "endpoint_record!! on the last trace's tracer traces as a new tracer does, and allocates less ($element)" for element in (Float32, widen(Float32))
    settings = PathFollowingSettings{element}(; max_steps = STEP_BUDGET)
    passes = [random_linear_pass(Xoshiro(seed), 6, element) for seed in 21:26]
    plan, flat, tracer = accepting_plan(settings, first(passes), 6), zeros(element, 6), nothing
    for pass in passes
        game = LogitGame(pass, element(4))
        (; point, iterate, record, tracer) = endpoint_record!!(game, flat, plan, tracer)
        reused, fresh = traced_result(record, collect(point), collect(iterate), (;)), recorded_result(game, flat, plan)
        @test is_error(reused) == is_error(fresh)
        is_error(fresh) && continue
        @test unwrap(reused).steps == unwrap(fresh).steps
        @test isapprox(unwrap(reused).logits, unwrap(fresh).logits; rtol = sqrt(eps(element)))
    end
    game = LogitGame(last(passes), element(4))
    pass_work = GameTracing.pass_workspace(game.pass!!, flat)
    problem = GameTracing.path_problem(game.pass!!, flat, GameTracing.trace_start(game, flat, pass_work), pass_work)
    GameTracing.plan_init(problem, plan)
    fresh_run = endpoint_record!!(game, flat, plan, nothing)
    reused_run = endpoint_record!!(game, flat, plan, tracer)
    @test reused_run.point === tracer.point
    @test reused_run.record.steps > 0 && reused_run.record.steps == fresh_run.record.steps
    @test reused_run.record.corrections == fresh_run.record.corrections
    setup = @allocated GameTracing.plan_init(problem, plan)
    reused = @allocated endpoint_record!!(game, flat, plan, tracer)
    fresh = @allocated endpoint_record!!(game, flat, plan, nothing)
    # The steps allocate alike in both traces, so the reused tracer saves most of its setup bytes.
    # The share varies with dependency versions: 72% at the oldest compatible versions, more at the newest.
    @test setup > 0
    @test fresh - reused > setup / 2
    other = accepting_plan(PathFollowingSettings{element}(; max_steps = STEP_BUDGET, max_step = element(1) / 8), first(passes), 6)
    @test_throws "another plan's algorithm" endpoint_record!!(game, flat, other, tracer)
end

"""
Warm up PathFollowing's `trace!!` from the start of `tracer`'s problem to `precision` under `plan`.
Return `(; steps, landed, bytes)` from the measured landing on the restarted tracer.
"""
function restarted_landing(tracer::PathFollowing.Tracer{E}, plan::EndpointPlan, precision::E)::NamedTuple where {E <: Real}
    (; problem) = tracer
    first_step = GameTracing.opening_step(problem.system!!.game, plan.step_metric, plan.max_step)
    restart()::PathFollowing.Tracer{E} = unwrap(PathFollowing.reinit!!(tracer, problem; first_step))
    bound, watch = PathFollowing.Bound(length(problem.start), precision), GameTracing.StepWatch(GameTracing.AcceptAll(), GameTracing.QuietSteps())
    land(restarted::PathFollowing.Tracer{E})::NamedTuple = NamedTuple{(:tracer, :round)}(
        PathFollowing.trace!!(nothing, restarted, bound, plan.max_steps, watch; pins = false),
    )
    warmed = land(restart())
    restarted = restart()
    bytes = @allocated (measured = land(restarted))
    landed = warmed.round.stop == measured.round.stop == PathFollowing.Landed && last(measured.tracer.point) == precision
    return (; steps = measured.tracer.steps, landed, bytes)
end

# This pins the code alone. Julia 1.13's JIT link race also boxed each step's tracer, bound and result (2,640 bytes),
# but only after a first call on many threads.
@testset "a warm landing on a restarted host tracer allocates nothing, whatever its step count ($element)" for element in (Float32, widen(Float32))
    gains = NormalFormGains(map(table -> element.(table), SLOW_REGRET_GAME))
    width = logit_count(gains)
    plan, flat = accepting_plan(PathFollowingSettings{element}(; max_steps = STEP_BUDGET), gains, width), zeros(element, width)
    tracer = endpoint_record!!(LogitGame(gains, element(16)), flat, plan, nothing).tracer
    short, long = (restarted_landing(tracer, plan, element(precision)) for precision in (1, 16))
    @test short.landed && long.landed
    @test 0 < short.steps < long.steps
    @test short.bytes == 0 && long.bytes == 0
end

@testset "endpoint_record!! with a previous tracer uses the new flat's group memory ($element)" for element in (Float32, widen(Float32))
    pass = LinearGainPass(element[0 1; 1 0], element[1 // 2, -1 // 4])
    game = LogitGame(pass, element(2))
    plan = accepting_plan(PathFollowingSettings{element}(; max_steps = STEP_BUDGET, linear_solver = GroupLU()), pass, 2)
    previous = nothing
    for _ in 1:2
        flat = group_flat(element, 2, 2048)
        (; point, iterate, record, tracer) = endpoint_record!!(game, flat, plan, previous)
        previous = tracer
        @test !is_error(traced_result(record, collect(point), collect(iterate), (;)))
        @test last(point) == game.target_precision
    end
end

@testset "endpoint_record!! drops the tracer after a restart fails to initialize ($element)" for element in (Float32, widen(Float32))
    pass = LinearGainPass(element[0 1; 1 0], element[1 // 2, -1 // 4])
    target = element(2)
    game = LogitGame(NaNSlopePass(pass, 2 * target), target)
    broken = LogitGame(NaNSlopePass(pass, zero(element)), target)
    settings = PathFollowingSettings{element}(; max_steps = STEP_BUDGET)
    plan, flat = accepting_plan(settings, game.pass!!, 2), zeros(element, 2)
    previous = endpoint_record!!(game, flat, plan, nothing).tracer
    @test previous isa PathFollowing.Tracer
    failed = endpoint_record!!(broken, flat, plan, previous)
    @test failed.record.stop == EndpointStop.StepFailed(PathFollowing.StepFailure.NotFiniteStart{element}())
    @test isnothing(failed.tracer)
    (; point, iterate, record) = endpoint_record!!(game, flat, plan, failed.tracer)
    @test !is_error(traced_result(record, collect(point), collect(iterate), (;)))
end

@testset "endpoint_record!! fails as trace_endpoint at the start, at a zero target and past the step budget ($element)" for element in (Float32, widen(Float32))
    linear = LinearGainPass(element[0 1; 1 0], element[1 // 2, -1 // 4])
    plain = PathFollowingSettings{element}(; max_steps = STEP_BUDGET)
    grouped = PathFollowingSettings{element}(; max_steps = STEP_BUDGET, linear_solver = GroupLU())
    # A NaN gain shows in the start's gaps; a NaN slope only in the tangent's system; one step spends a budget of one.
    cases = [
        (LinearGainPass(zeros(element, 1, 1), element[NaN32]), 1, element(2), EndpointStop.NotFiniteGaps{element}(), STEP_BUDGET),
        (NaNSlopePass(linear, 0), 2, element(2), EndpointStop.StepFailed(PathFollowing.StepFailure.NotFiniteStart{element}()), STEP_BUDGET),
        (linear, 2, element(2), EndpointStop.StepFailed(PathFollowing.StepFailure.TooManySteps{element}()), 1),
    ]
    for (pass, width, target, stop, max_steps) in cases, (settings, flat) in ((plain, zeros(element, width)), (grouped, group_flat(element, width, 2048)))
        budgeted = PathFollowingSettings{element}(; max_steps, settings.linear_solver)
        point, iterate, record = endpoint_record!!(LogitGame(pass, target), flat, accepting_plan(budgeted, pass, width))
        @test record.stop == stop
        reference = unwrap_error(trace_endpoint(LogitGame(pass, target), width, PathFollowingSettings{element}(; max_steps)))
        failure = unwrap_error(traced_result(record, collect(point), collect(iterate), (;)))
        @test (failure.cause, failure.engine, failure.stop.steps) == (reference.cause, reference.engine, reference.stop.steps)
        @test isequal(failure.stop.gaps, reference.stop.gaps) || flat isa GroupVector
    end
    # A zero target lands at the flat start, with no step.
    for flat in (zeros(element, 2), group_flat(element, 2, 2048))
        game = LogitGame(linear, zero(element))
        plan = accepting_plan(grouped, linear, 2)
        point, iterate, record = endpoint_record!!(game, flat, plan)
        @test (record.stop, record.steps, record.corrections) == (EndpointStop.Landed(zero(element)), 0, 0)
        landed = unwrap(traced_result(record, collect(point), collect(iterate), (;)))
        @test (landed.logits, landed.steps, landed.logit_accuracy) == (zeros(element, 2), 0, 0)
        started = endpoint_record!!(game, flat, plan, nothing)
        @test started.record == record && isnothing(started.tracer)
        @test collect(started.point) == collect(point) && collect(started.iterate) == collect(iterate)
    end
end

@testset "an EndpointPlan of equal ranges and GroupLU is isbits, of one type for every player count ($element)" for element in (Float32, widen(Float32))
    grouped = PathFollowingSettings{element}(; max_steps = STEP_BUDGET, linear_solver = GroupLU())
    plans = [accepting_plan(grouped, random_linear_pass(Xoshiro(width), width, element), width) for width in 1:16]
    @test all(isbits, plans)
    @test allequal(typeof.(plans))
    # A plan serves only games of its width and ranges, in any container: a tuple `(1:1,)` serves as `EqualRanges(1, 1)`.
    @test GameTracing.plan_serves(plans[1], ThresholdPass(element(1 // 2), element(1 // 2)), zeros(element, 1))
    three = random_linear_pass(Xoshiro(3), 3, element)
    @test_throws "other logit ranges or width" endpoint_record!!(LogitGame(three, element(2)), group_flat(element, 3, 2048), plans[2])
    @test_throws "other logit ranges or width" endpoint_record!!(LogitGame(three, element(2)), group_flat(element, 2, 2048), plans[3])
    # One player of three logits has the width of three players of one, and other ranges.
    pooled = LogitGame(PooledGains(three, 3), element(2))
    @test_throws "other logit ranges or width" endpoint_record!!(pooled, zeros(element, 3), accepting_plan(grouped, three, 3))
end

# One trace per one-lane workgroup, on the CPU backend: the arithmetic of a GPU trace, with no barrier to run.
@kernel function endpoint_kernel!(points::AbstractMatrix{E}, iterates::AbstractMatrix{E}, records::AbstractVector, game::LogitGame, plan::EndpointPlan) where {E}
    floats = @localmem E (512,)
    cursor = @localmem Int (1,)
    # Each index on its own line: on the CPU, KernelAbstractions 0.9.36 gives no nested `@index` its work item.
    lane = @index(Local, Linear)
    trace = @index(Group, Linear)
    memory = reset_memory!(GroupMemory(floats, cursor, lane, prod(@groupsize()), LoneLane()))
    point, iterate, record = endpoint_record!!(game, fill!(group_array(memory, E, (size(points, 1) - 1,)), zero(E)), plan)
    copyto!(view(points, :, trace), point)
    copyto!(view(iterates, :, trace), iterate)
    records[trace] = record
end

"""
Each of `traces` traces of `game` under `plan` by `kernel`, `endpoint_kernel!` of one-lane groups on the CPU backend:
its point and `TraceResult`. The testsets build `kernel`, as fatou's call-arity reads a `@kernel` as a plain function.
"""
function kernel_results(
        kernel::KernelAbstractions.Kernel, game::LogitGame, plan::EndpointPlan, width::Integer, traces::Integer, ::Type{E},
    )::Vector where {E <: Real}
    points, iterates = fill(E(NaN32), width + 1, traces), fill(E(NaN32), width + 1, traces)
    records = Vector{EndpointRecord{E}}(undef, traces)
    kernel(points, iterates, records, game, plan; ndrange = traces)
    KernelAbstractions.synchronize(KernelAbstractions.get_backend(points))
    return [(points[:, trace], traced_result(records[trace], points[:, trace], iterates[:, trace], (;))) for trace in 1:traces]
end

@testset "a CPU-backend kernel of one-lane workgroups lands each game where trace_endpoint does ($element)" for element in (Float32, widen(Float32))
    grouped = PathFollowingSettings{element}(; max_steps = STEP_BUDGET, linear_solver = GroupLU())
    kernel = endpoint_kernel!(KernelAbstractions.CPU(), 1)
    for (; pass, width, target) in endpoint_cases(element)[1:2]
        hosted = static_pass(pass)
        reference = unwrap(trace_endpoint(LogitGame(pass, target), width, PathFollowingSettings{element}(; max_steps = STEP_BUDGET)))
        for (_, result) in kernel_results(kernel, LogitGame(hosted, target), accepting_plan(grouped, hosted, width), width, 2, element)
            @test maximum(abs, unwrap(result).logits .- reference.logits) <= settle_bound(grouped.distance, pass, reference.logits)
        end
    end
end

@testset "a CPU-backend kernel's unsettled endpoint check reports its own iterate ($element)" for element in (Float32, widen(Float32))
    # No tolerance and no ulps: a check lands only where its correction moves nothing.
    strict = PathFollowingSettings{element}(; max_steps = STEP_BUDGET, linear_solver = GroupLU(), endpoint_tolerance = 0, endpoint_ulps = 0)
    kernel, unsettled = endpoint_kernel!(KernelAbstractions.CPU(), 1), 0
    # One width: each width is another kernel to compile.
    width = 4
    for seed in 2:7
        pass = static_pass(random_linear_pass(Xoshiro(seed), width, element))
        (point, result), = kernel_results(kernel, LogitGame(pass, element(4)), accepting_plan(strict, pass, width), width, 1, element)
        if is_error(result)
            # The failure holds the check's iterate, whose move from the endpoint is the correction it records.
            unsettled += 1
            failure = unwrap_error(result)
            @test stalls_off_endpoint(failure, point)
            moved = GameTracing.log_probability_change(point, failure.cause.stall.iterate, GameTracing.logit_ranges(pass))
            # The correction is a difference of near-equal numbers, and the kernel rounds apart from the host.
            @test isapprox(moved, failure.cause.stall.correction; rtol = sqrt(eps(element)), atol = 4 * eps(element))
        else
            @test iszero(unwrap(result).logit_accuracy)
        end
    end
    @test unsettled >= 3
end

@testset "EqualRanges tiles its players' logits in order" begin
    ranges = EqualRanges(3, 2)
    @test ranges == [1:2, 3:4, 5:6] && size(ranges) == (3,) && isbits(ranges)
    @test typeof(EqualRanges(16, 1)) == typeof(ranges)
    @test GameTracing.checked_ranges(ranges, 6) === ranges
    @test_throws r"do not tile" GameTracing.checked_ranges(ranges, 5)
    @test_throws BoundsError ranges[4]
    @test_throws "non-negative" EqualRanges(-1, 1)
    @test_throws "non-negative" EqualRanges(1, -1)
    @test isempty(EqualRanges(0, 2)) && EqualRanges(2, 0) == [1:0, 1:0]
end

@testset "a logit's player comes from tuple or equal ranges, and a logit outside them throws" begin
    for (ranges, players) in (((1:2, 3:3, 4:6), [1, 1, 2, 3, 3, 3]), (EqualRanges(3, 2), [1, 1, 2, 2, 3, 3]))
        @test GameTracing.logit_player.((ranges,), 1:6) == players
        @test_throws BoundsError GameTracing.logit_player(ranges, 0)
        @test_throws BoundsError GameTracing.logit_player(ranges, 7)
    end
    @test_throws BoundsError GameTracing.logit_player(EqualRanges(2, 0), 1)
end

@testset "a freeze in group memory holds each probability a Vector freeze does ($element)" for element in (Float32, widen(Float32))
    rng = Xoshiro(3)
    for ranges in ((1:2, 3:3, 4:6), EqualRanges(3, 2)), _ in 1:4
        point = [3 .* randn(rng, element, 6); one(element)]
        metric = GameTracing.FisherMetric(ranges, one(element), GameTracing.LogPrecisionTerm, one(element), one(element))
        hosted = PathFollowing.frozen_metric(metric, point)
        grouped = PathFollowing.frozen_metric(metric, copyto!(group_flat(element, 7, 64), point))
        @test collect(grouped.probabilities) ≈ hosted.probabilities rtol = 4 * eps(element)
        @test collect(grouped.references) ≈ hosted.references rtol = 4 * eps(element)
    end
end
