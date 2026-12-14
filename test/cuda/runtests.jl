# `endpoint_record!!` on CUDA: one compile per float type lands `LinearGainPass` games of 1 to 16 players where
# `trace_endpoint` does, with no device allocation or recursion. Timings give µs per correction. Run with
# `--project=test/cuda`; use `batch` for batch and array checks or `timing` for timings.
using GameTracing
using GameTracing: EndpointPlan, EndpointRecord, EndpointStop, endpoint_record!!, traced_result
using CUDA: CUDA, CUDABackend, CuArray
using ErrorTypes: is_error, unwrap, unwrap_error
using GPUCompiler: GPUCompiler
using KernelAbstractions: KernelAbstractions, @groupsize, @index, @kernel, @localmem
using Moshi.Data: isa_variant
using PathFollowing: PathFollowing, GroupBarrier, GroupLU, GroupMemory, LoneLane, group_array, reset_memory!
using Printf: @printf, @sprintf
using Random: Xoshiro
using Test: @test, @testset

include("../games.jl")
include(joinpath(pkgdir(PathFollowing), "test", "cuda", "device_checks.jl"))

"""PathFollowing's test systems, apart from GameTracing's games, for `call_cycle`."""
module PathFollowingTests
    using PathFollowing
    using CommonSolve: init
    using ErrorTypes: is_error, unwrap
    using LinearSolve: LUFactorization
    using StaticArrays: SMatrix, SVector
    include(joinpath(pkgdir(PathFollowing), "test", "common.jl"))
end
using .PathFollowingTests: call_cycle

# A 16-player trace takes 1285 floats; the host check below throws past this.
const FLOATS = 2048
const MAX_WIDTH = 16
# Every game traces to this precision.
const TARGET = 4

# One game per workgroup, every lane of the group tracing it in the group's shared memory.
# KernelAbstractions hoists `@localmem` above the body, so the element type comes from the `where` clause.
@kernel function endpoint_kernel!(points::AbstractMatrix{E}, iterates, records, interactions, stand_alones, widths, plans, target) where {E}
    floats = @localmem E (FLOATS,)
    cursor = @localmem Int (1,)
    lane = @index(Local, Linear)
    game = @index(Group, Linear)
    memory = GroupMemory(floats, cursor, lane, prod(@groupsize()), GroupBarrier())
    outputs = (view(points, :, game), view(iterates, :, game))
    device_endpoint!(outputs, records, memory, game, interactions, stand_alones, widths[game], plans, target)
end

"""
Game `game` of `interactions` and `stand_alones` in its first `width` players, traced to `target` in group `memory`
under `plans[width]` (`endpoint_record!!`). The lanes split writing its point and the endpoint check's iterate into
`outputs`; lane 1 writes its record.
"""
function device_endpoint!(
        outputs::NTuple{2, AbstractVector{E}}, records::AbstractVector, memory::GroupMemory, game::Integer,
        interactions::AbstractArray{E, 3}, stand_alones::AbstractMatrix{E}, width::Integer, plans::AbstractVector, target::E,
    )::Nothing where {E <: Real}
    reset_memory!(memory)
    pass = LinearGainPass(view(interactions, 1:width, 1:width, game), view(stand_alones, 1:width, game))
    landed, iterate, record = endpoint_record!!(LogitGame(pass, target), fill!(group_array(memory, E, (width,)), zero(E)), plans[width])
    for entry in memory.lane:memory.lanes:(width + 1)
        first(outputs)[entry], last(outputs)[entry] = landed[entry], iterate[entry]
    end
    if memory.lane == 1
        records[game] = record
    end
    return nothing
end

"""Random games of the players `widths` (`random_linear_pass`), padded into `MAX_WIDTH` arrays, and their passes."""
function padded_games(::Type{E}, widths::AbstractVector{Int}, seed::Integer)::NamedTuple where {E <: Real}
    rng = Xoshiro(seed)
    passes = [random_linear_pass(rng, width, E) for width in widths]
    interactions, stand_alones = zeros(E, MAX_WIDTH, MAX_WIDTH, length(widths)), zeros(E, MAX_WIDTH, length(widths))
    for (game, (pass, width)) in enumerate(zip(passes, widths))
        interactions[1:width, 1:width, game] .= pass.interaction
        stand_alones[1:width, game] .= pass.stand_alone
    end
    return (; interactions, stand_alones, passes)
end

"""The `EndpointPlan` of `settings` for each width 1 to `MAX_WIDTH`: all of one isbits type, so one device vector holds them."""
function width_plans(settings::PathFollowingSettings{E})::Vector{<:EndpointPlan} where {E <: Real}
    accept = GameTracing.PositivePrecision(GameTracing.AcceptAll())
    plans = [EndpointPlan(settings, LinearGainPass(zeros(E, width, width), zeros(E, width)), zeros(E, width + 1), accept) for width in 1:MAX_WIDTH]
    isconcretetype(eltype(plans)) && all(isbits, plans) || error("the plans of widths 1 to $MAX_WIDTH differ in type or are not isbits")
    return plans
end

"""
The kernel's arguments for the games of `widths` (`padded_games`), in its order: device points, iterates and records,
the games, their widths, the plans and the target.
"""
function endpoint_arguments(games::NamedTuple, widths::AbstractVector{Int}, plans::CuArray, target::E)::NamedTuple where {E <: Real}
    points, iterates = (CuArray(fill(E(NaN32), MAX_WIDTH + 1, length(widths))) for _ in 1:2)
    records = CuArray{EndpointRecord{E}}(undef, length(widths))
    interactions, stand_alones = CuArray(games.interactions), CuArray(games.stand_alones)
    return (; points, iterates, records, interactions, stand_alones, widths = CuArray(collect(widths)), plans, target)
end

"""Each game's `TraceResult` from the points, iterates and records of `arguments` (`endpoint_arguments`), after a launch."""
function device_results(arguments::NamedTuple, widths::AbstractVector{Int})::Vector
    points, iterates, records = Array(arguments.points), Array(arguments.iterates), Array(arguments.records)
    return [traced_result(records[game], points[1:(width + 1), game], iterates[1:(width + 1), game], (;)) for (game, width) in enumerate(widths)]
end

# The configuration PathFollowing's README tells users to launch on.
backend = CUDABackend(; always_inline = true)
println(CUDA.name(CUDA.device()), ", CUDA ", CUDA.runtime_version(), ", CUDA.jl ", pkgversion(CUDA), ", GPUCompiler ", pkgversion(GPUCompiler))
launched(arguments::NamedTuple, lanes::Integer)::Function =
    () -> endpoint_kernel!(backend)(arguments...; ndrange = lanes * length(arguments.widths), workgroupsize = lanes)

if isempty(ARGS) || ARGS == ["batch"]
    CUDA.allowscalar(false)
    @testset "CUDA $element: ThresholdPass writes its gain and slopes on the device" for element in (Float32, widen(Float32))
        pass = ThresholdPass(element(6), element(3))
        logits = element[1 // 4]
        outputs = (zeros(element, 1), zeros(element, 1, 1), zeros(element, 1))
        device_outputs = map(CuArray, outputs)
        actual = pass(device_outputs..., CuArray(logits), one(element))
        expected = pass(outputs..., logits, one(element))
        @test all(map((device, host) -> isapprox(Array(device), host; rtol = 8 * eps(element)), actual, expected))
    end

    @testset "CUDA $element: the public batch API agrees with host traces and preserves a failed start" for element in (Float32, widen(Float32))
        first_game = (element[1 1; 0 0], element[0 1; 0 1])
        second_game = map(table -> -table, first_game)
        invalid_game = (element[NaN32 0; 0 0], zeros(element, 2, 2))
        games = static_game.([first_game, invalid_game, second_game])
        settings = batch_settings(element)
        target = element(TARGET)
        host = logit_solve_lambda_batch(games, target; settings, backend = KernelAbstractions.CPU(), workgroupsize = 2)
        device = logit_solve_lambda_batch(games, target; settings, backend = CUDABackend(), workgroupsize = 2)
        @test is_error.(device) == is_error.(host) == [false, true, false]
        @test unwrap_error(device[2]).cause == unwrap_error(host[2]).cause
        for index in (1, 3)
            reference, result = unwrap(host[index]), unwrap(device[index])
            @test result.lam == reference.lam == target
            @test isapprox(result.logits, reference.logits; atol = 256 * eps(element))
        end
    end
end

checks_chosen = isempty(ARGS)
for element in (Float32, widen(Float32))
    checks_chosen || break
    grouped = PathFollowingSettings{element}(; max_steps = STEP_BUDGET, linear_solver = GroupLU())
    plain = PathFollowingSettings{element}(; max_steps = STEP_BUDGET)
    plans = CuArray(width_plans(grouped))
    @testset "CUDA $element: one compile lands games of 1 to $MAX_WIDTH players where trace_endpoint does, with no device allocation or recursion" begin
        # One lane on the host first: a trace past `FLOATS` throws here, where a GPU reports only a bad address.
        widest = random_linear_pass(Xoshiro(0), MAX_WIDTH, element)
        memory = reset_memory!(GroupMemory(zeros(element, FLOATS), zeros(Int, 1), 1, 1, LoneLane()))
        endpoint_record!!(LogitGame(widest, element(TARGET)), fill!(group_array(memory, element, (MAX_WIDTH,)), zero(element)), width_plans(grouped)[MAX_WIDTH])
        println("host, $MAX_WIDTH players: $(memory.cursor[1]) of $FLOATS floats")
        widths = repeat(1:MAX_WIDTH, 4)
        games = padded_games(element, widths, 1)
        references = [unwrap(trace_endpoint(LogitGame(pass, element(TARGET)), width, plain)) for (pass, width) in zip(games.passes, widths)]
        for lanes in (32, 256)
            arguments = endpoint_arguments(games, widths, plans, element(TARGET))
            launch = launched(arguments, lanes)
            # GPUCompiler compiles anew, and caches nothing, under an IR hook: so only the first lane count reads the IR.
            if lanes == 32
                seconds = @elapsed ir = device_ir(launch)
                @test occursin("define", ir) && !allocates(ir)
                @test call_cycle(ir) === nothing
            else
                seconds = @elapsed launch()
            end
            KernelAbstractions.synchronize(backend)
            @printf("first launch, %s, %d lanes, %d games of 1 to %d players: %.2f s\n", element, lanes, length(widths), MAX_WIDTH, seconds)
            results = device_results(arguments, widths)
            @test !any(is_error, results)
            any(is_error, results) && continue
            gaps = [maximum(abs, unwrap(result).logits .- reference.logits) for (result, reference) in zip(results, references)]
            bounds = [settle_bound(plain.distance, pass, reference.logits) for (pass, reference) in zip(games.passes, references)]
            @test all(gaps .<= bounds)
            same_steps = count(unwrap(result).steps == reference.steps for (result, reference) in zip(results, references))
            @printf("%s, %d lanes: largest gap %.3g of bound %.3g; %d of %d games take the host's steps\n", element, lanes, maximum(gaps), minimum(bounds), same_steps, length(widths))
        end
    end
    @testset "CUDA $element: an endpoint check that cannot settle reports its own iterate, on the one compile" begin
        # No tolerance and no ulps: every correction that moves the endpoint leaves it unsettled.
        strict = PathFollowingSettings{element}(; max_steps = STEP_BUDGET, linear_solver = GroupLU(), endpoint_tolerance = 0, endpoint_ulps = 0)
        widths = repeat(1:MAX_WIDTH, 4)
        arguments = endpoint_arguments(padded_games(element, widths, 1), widths, CuArray(width_plans(strict)), element(TARGET))
        seconds = @elapsed (launched(arguments, 32)(); KernelAbstractions.synchronize(backend))
        @test seconds < 1
        unsettled = [isa_variant(record.stop, EndpointStop.UnsettledCheck) for record in Array(arguments.records)]
        @printf("%s: %d of %d games leave the strict endpoint check unsettled\n", element, count(unsettled), length(widths))
        @test count(unsettled) >= length(widths) ÷ 2
        results, points = device_results(arguments, widths), Array(arguments.points)
        for (game, width) in enumerate(widths)
            if unsettled[game]
                @test stalls_off_endpoint(unwrap_error(results[game]), points[1:(width + 1), game])
            else
                @test iszero(unwrap(results[game]).logit_accuracy)
            end
        end
    end
    @testset "CUDA $element: each width launches on the one compile, in one argument type" begin
        arguments = [endpoint_arguments(padded_games(element, [width], width), [width], plans, element(TARGET)) for width in 1:MAX_WIDTH]
        @test allequal(typeof.(arguments))
        # A compile takes seconds; a launch of one game takes milliseconds.
        seconds = [@elapsed((launched(argument, 32)(); KernelAbstractions.synchronize(backend))) for argument in arguments]
        @printf("%s first launch per width 1 to %d, ms: %s\n", element, MAX_WIDTH, join((@sprintf("%.1f", 1000 * second) for second in seconds), " "))
        @test maximum(seconds) < 1
        @test !any(is_error, reduce(vcat, (device_results(argument, [width]) for (width, argument) in enumerate(arguments))))
    end
end

# Float32 only: consumer GPUs run Float64 at 1/64 rate or slower.
timing_chosen = isempty(ARGS) || ARGS == ["timing"]
timing_chosen && println("coordinates, lanes, games, steps per game, corrections per game, ms, µs per correction of one game, ns per correction over all games")
for width in (3, 9, 15)
    timing_chosen || break
    element = Float32
    plans = CuArray(width_plans(PathFollowingSettings{element}(; max_steps = STEP_BUDGET, linear_solver = GroupLU())))
    for lanes in (32, 256), games in (1, 1024)
        widths = fill(width, games)
        arguments = endpoint_arguments(padded_games(element, widths, width), widths, plans, element(TARGET))
        launch = launched(arguments, lanes)
        first_seconds = @elapsed (launch(); KernelAbstractions.synchronize(backend))
        seconds = minimum(1:5) do _
            CUDA.@elapsed (launch(); KernelAbstractions.synchronize(backend))
        end
        # A failed trace corrects less, so its timing would read fast.
        results = device_results(arguments, widths)
        any(is_error, results) && error(lazy"endpoint traces of $width players failed in games $(findall(is_error, results))")
        records = Array(arguments.records)
        corrections, steps = sum(record -> record.corrections, records), sum(record -> record.steps, records)
        @printf(
            "%d, %d, %d, %.1f, %.1f, %.3f, %.2f, %.1f\n", width + 1, lanes, games, steps / games, corrections / games,
            1000 * seconds, 10^6 * seconds / (corrections / games), 10^9 * seconds / corrections
        )
        @printf("first launch, %d coordinates, %d lanes, %d games: %.2f s\n", width + 1, lanes, games, first_seconds)
    end
end
