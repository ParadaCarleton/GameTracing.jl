# `endpoint_record!!` on CUDA: one compile per float type lands `LinearGainPass` games of 1 to 16 players where
# `trace_endpoint` does, with no device allocation or recursion. Timings give µs per correction. Run with
# `--project=test/cuda`; `timing` runs the timings only.
using GameTracing
using GameTracing: EndpointPlan, EndpointRecord, endpoint_record!!, traced_result
using CUDA: CUDA, CUDABackend, CuArray
using ErrorTypes: is_error, unwrap
using GPUCompiler: GPUCompiler
using KernelAbstractions: KernelAbstractions, @groupsize, @index, @kernel, @localmem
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
@kernel function endpoint_kernel!(points::AbstractMatrix{E}, records, interactions, stand_alones, widths, plans, target) where {E}
    floats = @localmem E (FLOATS,)
    cursor = @localmem Int (1,)
    memory = GroupMemory(floats, cursor, @index(Local, Linear), prod(@groupsize()), GroupBarrier())
    game = @index(Group, Linear)
    device_endpoint!(view(points, :, game), records, memory, game, interactions, stand_alones, widths[game], plans, target)
end

"""
Game `game` of `interactions` and `stand_alones` in its first `width` players, traced to `target` in group `memory`
under `plans[width]` (`endpoint_record!!`). The lanes split writing its point into `point`; lane 1 writes its record.
"""
function device_endpoint!(
        point::AbstractVector{E}, records::AbstractVector, memory::GroupMemory, game::Integer, interactions::AbstractArray{E, 3},
        stand_alones::AbstractMatrix{E}, width::Integer, plans::AbstractVector, target::E,
    )::Nothing where {E <: Real}
    reset_memory!(memory)
    pass = LinearGainPass(view(interactions, 1:width, 1:width, game), view(stand_alones, 1:width, game))
    landed, _, record = endpoint_record!!(LogitGame(pass, target), fill!(group_array(memory, E, (width,)), zero(E)), plans[width])
    for entry in memory.lane:memory.lanes:(width + 1)
        point[entry] = landed[entry]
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

"""The kernel's arguments for the games of `widths` (`padded_games`): device points, records, games, widths, plans and target."""
function endpoint_arguments(games::NamedTuple, widths::AbstractVector{Int}, plans::CuArray, target::E)::Tuple where {E <: Real}
    points, records = CuArray(fill(E(NaN), MAX_WIDTH + 1, length(widths))), CuArray{EndpointRecord{E}}(undef, length(widths))
    return (points, records, CuArray(games.interactions), CuArray(games.stand_alones), CuArray(collect(widths)), plans, target)
end

"""Each game's `TraceResult` from the points and records of `arguments` (`endpoint_arguments`), after a launch."""
function device_results(arguments::Tuple, widths::AbstractVector{Int})::Vector
    points, records = Array(arguments[1]), Array(arguments[2])
    return [traced_result(records[game], points[1:(width + 1), game], points[1:(width + 1), game], (;)) for (game, width) in enumerate(widths)]
end

# The configuration PathFollowing's README tells users to launch on.
backend = CUDABackend(; always_inline = true)
println(CUDA.name(CUDA.device()), ", CUDA ", CUDA.runtime_version(), ", CUDA.jl ", pkgversion(CUDA), ", GPUCompiler ", pkgversion(GPUCompiler))
launched(arguments::Tuple, lanes::Integer)::Function =
    () -> endpoint_kernel!(backend)(arguments...; ndrange = lanes * length(arguments[5]), workgroupsize = lanes)

checks_chosen = isempty(ARGS)
for E in (Float32, Float64)
    checks_chosen || break
    grouped = PathFollowingSettings{E}(; max_steps = STEP_BUDGET, linear_solver = GroupLU())
    plain = PathFollowingSettings{E}(; max_steps = STEP_BUDGET)
    plans = CuArray(width_plans(grouped))
    @testset "CUDA $E: one compile lands games of 1 to $MAX_WIDTH players where trace_endpoint does, with no device allocation or recursion" begin
        # One lane on the host first: a trace past `FLOATS` throws here, where a GPU reports only a bad address.
        widest = random_linear_pass(Xoshiro(0), MAX_WIDTH, E)
        memory = reset_memory!(GroupMemory(zeros(E, FLOATS), zeros(Int, 1), 1, 1, LoneLane()))
        endpoint_record!!(LogitGame(widest, E(TARGET)), fill!(group_array(memory, E, (MAX_WIDTH,)), zero(E)), width_plans(grouped)[MAX_WIDTH])
        println("host, $MAX_WIDTH players: $(memory.cursor[1]) of $FLOATS floats")
        widths = repeat(1:MAX_WIDTH, 4)
        games = padded_games(E, widths, 1)
        references = [unwrap(trace_endpoint(LogitGame(pass, E(TARGET)), width, plain)) for (pass, width) in zip(games.passes, widths)]
        for lanes in (32, 256)
            arguments = endpoint_arguments(games, widths, plans, E(TARGET))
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
            @printf("first launch, %s, %d lanes, %d games of 1 to %d players: %.2f s\n", E, lanes, length(widths), MAX_WIDTH, seconds)
            results = device_results(arguments, widths)
            @test !any(is_error, results)
            any(is_error, results) && continue
            gaps = [maximum(abs, unwrap(result).logits .- reference.logits) for (result, reference) in zip(results, references)]
            bounds = [settle_bound(plain.distance, pass, reference.logits) for (pass, reference) in zip(games.passes, references)]
            @test all(gaps .<= bounds)
            same_steps = count(unwrap(result).steps == reference.steps for (result, reference) in zip(results, references))
            @printf("%s, %d lanes: largest gap %.3g of bound %.3g; %d of %d games take the host's steps\n", E, lanes, maximum(gaps), minimum(bounds), same_steps, length(widths))
        end
    end
    @testset "CUDA $E: each width launches on the one compile, in one argument type" begin
        arguments = [endpoint_arguments(padded_games(E, [width], width), [width], plans, E(TARGET)) for width in 1:MAX_WIDTH]
        @test allequal(map(argument -> typeof.(argument), arguments))
        # A compile takes seconds; a launch of one game takes milliseconds.
        seconds = [@elapsed((launched(argument, 32)(); KernelAbstractions.synchronize(backend))) for argument in arguments]
        @printf("%s first launch per width 1 to %d, ms: %s\n", E, MAX_WIDTH, join((@sprintf("%.1f", 1.0e3 * second) for second in seconds), " "))
        @test maximum(seconds) < 1
        @test !any(is_error, reduce(vcat, (device_results(argument, [width]) for (width, argument) in enumerate(arguments))))
    end
end

# Float32 only: both GPUs run Float64 at 1/64 rate or slower.
timing_chosen = isempty(ARGS) || ARGS == ["timing"]
timing_chosen && println("coordinates, lanes, games, steps per game, corrections per game, ms, µs per correction of one game, ns per correction over all games")
for width in (3, 9, 15)
    timing_chosen || break
    E = Float32
    plans = CuArray(width_plans(PathFollowingSettings{E}(; max_steps = STEP_BUDGET, linear_solver = GroupLU())))
    for lanes in (32, 256), games in (1, 1024)
        widths = fill(width, games)
        arguments = endpoint_arguments(padded_games(E, widths, width), widths, plans, E(TARGET))
        launch = launched(arguments, lanes)
        first_seconds = @elapsed (launch(); KernelAbstractions.synchronize(backend))
        seconds = minimum(1:5) do _
            CUDA.@elapsed (launch(); KernelAbstractions.synchronize(backend))
        end
        # A failed trace corrects less, so its timing would read fast.
        results = device_results(arguments, widths)
        any(is_error, results) && error(lazy"endpoint traces of $width players failed in games $(findall(is_error, results))")
        records = Array(arguments[2])
        corrections, steps = sum(record -> record.corrections, records), sum(record -> record.steps, records)
        @printf(
            "%d, %d, %d, %.1f, %.1f, %.3f, %.2f, %.1f\n", width + 1, lanes, games, steps / games, corrections / games,
            1.0e3 * seconds, 1.0e6 * seconds / (corrections / games), 1.0e9 * seconds / corrections
        )
        @printf("first launch, %d coordinates, %d lanes, %d games: %.2f s\n", width + 1, lanes, games, first_seconds)
    end
end
