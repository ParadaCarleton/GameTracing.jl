# Group storage on CUDA: each parity case traces step for step as a Vector start does on the host, the traces
# allocate nothing on the device, `group_solve!!` solves as on the host, and `TanhChain` timings give µs per
# correction. Run with `--project=test/cuda`.
using PathFollowing
using CommonSolve: init
using CUDA: CUDA, CUDABackend, CuArray
using ErrorTypes: is_error, unwrap
using GPUCompiler: GPUCompiler
using KernelAbstractions: KernelAbstractions, @groupsize, @index, @kernel, @localmem
using LinearSolve: LUFactorization, QRFactorization
using Printf: @printf
using StaticArrays: SMatrix, SVector
using Test: @test, @testset

include("../common.jl")
include("device_checks.jl")

const FLOATS = 2048

# One trace per workgroup, every lane of the group running it on the group's shared memory.
# KernelAbstractions hoists `@localmem` above the body, so the element type comes from the `where` clause.
@kernel function group_trace_kernel!(points::AbstractArray{E}, refusals, starts, directions, system, settings, first_step, bound, limit) where {E}
    floats = @localmem E (FLOATS,)
    cursor = @localmem Int (1,)
    memory = GroupMemory(floats, cursor, @index(Local, Linear), prod(@groupsize()), GroupBarrier())
    trace = @index(Group, Linear)
    record_group_trace!(
        view(points, :, :, trace), view(refusals, :, trace), memory, system, view(starts, :, trace), view(directions, :, trace),
        settings, first_step, bound, limit,
    )
end

# Each game's corrector iterations and accepted steps over `limit` steps of `TanhChain`.
@kernel function chain_kernel!(iterations, steps, starts::AbstractMatrix{E}, directions, settings, first_step, limit) where {E}
    floats = @localmem E (FLOATS,)
    cursor = @localmem Int (1,)
    memory = GroupMemory(floats, cursor, @index(Local, Linear), prod(@groupsize()), GroupBarrier())
    game = @index(Group, Linear)
    chain_trace!(iterations, steps, memory, game, view(starts, :, game), view(directions, :, game), settings, first_step, limit)
end

"""
`TanhChain` traced for `limit` steps from `start` in group `memory`; lane 1 writes its corrector iterations and its
accepted steps, or -1 steps when the trace does not start. A failed step ends the trace short of `limit`.
"""
function chain_trace!(
        iterations::AbstractVector{Int}, steps::AbstractVector{Int}, memory::GroupMemory, game::Integer, start::AbstractVector{E},
        direction::AbstractVector{E}, settings::PseudoArclength, first_step::E, limit::Integer,
    )::Nothing where {E <: Real}
    reset_memory!(memory)
    started = init(CurveProblem(TanhChain(), group_vector(memory, start), group_vector(memory, direction)), settings; first_step)
    total, taken = 0, -1
    if !is_error(started)
        taken = 0
        tracer = unwrap(started)
        for _ in 1:limit
            tracer, outcome = step!!(memory, tracer)
            is_error(outcome) && break
            total, taken = total + unwrap(outcome).iterations, taken + 1
        end
    end
    if memory.lane == 1
        iterations[game], steps[game] = total, taken
    end
    return nothing
end

# One system per workgroup: `group_solve!!` on every lane of the group, then lane 1 copies out the solution.
@kernel function group_solve_kernel!(solutions::AbstractMatrix{E}, solved, matrices::AbstractArray{E, 3}, rhs::AbstractMatrix{E}) where {E}
    floats = @localmem E (FLOATS,)
    cursor = @localmem Int (1,)
    memory = reset_memory!(GroupMemory(floats, cursor, @index(Local, Linear), prod(@groupsize()), GroupBarrier()))
    system = @index(Group, Linear)
    order = size(rhs, 1)
    matrix = copyto!(group_array(memory, E, (order, order)), view(matrices, :, :, system))
    column = copyto!(group_array(memory, E, (order,)), view(rhs, :, system))
    solution, ok = PathFollowing.group_solve!!(group_array(memory, E, (order,)), matrix, column)
    if memory.lane == 1
        solved[system] = ok
        for row in 1:order
            solutions[row, system] = solution[row]
        end
    end
end

"""
Eight systems of `order`, shifted toward the antidiagonal: a deterministic draw that the solve must pivot through. Each
moves 6 rows or more at orders 7-40, with condition numbers below 33. A shift of 1 on the diagonal gave `[0]` at order 1.
"""
function solve_systems(::Type{E}, order::Integer)::Tuple{Array{E, 3}, Matrix{E}} where {E <: Real}
    matrices = E[cospi(E(row * column + 3system) / 7) + 4(row + column == order + 1) for row in 1:order, column in 1:order, system in 1:8]
    return matrices, E[sinpi(E(row + 5system) / 11) for row in 1:order, system in 1:8]
end

"""`solve_systems` with column `cld(order, 2)` zeroed: singular systems, whose pivot there is exactly zero on any lane count."""
function singular_systems(::Type{E}, order::Integer)::Tuple{Array{E, 3}, Matrix{E}} where {E <: Real}
    matrices, rhs = solve_systems(E, order)
    matrices[:, cld(order, 2), :] .= 0
    return matrices, rhs
end

"""Each of `matrices \\ rhs` by `group_solve!!` on one host lane: its solution and whether it solved."""
function host_solves(matrices::Array{E, 3}, rhs::Matrix{E})::Vector{Tuple{Vector{E}, Bool}} where {E <: Real}
    order = size(rhs, 1)
    return map(axes(rhs, 2)) do system
        memory = GroupMemory(zeros(E, FLOATS), zeros(Int, 1), 1, 1, LoneLane())
        matrix, column = copyto!(group_array(memory, E, (order, order)), matrices[:, :, system]), copyto!(group_array(memory, E, (order,)), rhs[:, system])
        solution, solved = PathFollowing.group_solve!!(group_array(memory, E, (order,)), matrix, column)
        (collect(solution), solved)
    end
end

"""`group_solve_kernel!` of each of `matrices \\ rhs` on `lanes` lanes: the solutions and whether each solved, on the host."""
function device_solves(matrices::Array{E, 3}, rhs::Matrix{E}, lanes::Integer)::Tuple{Matrix{E}, Vector{Bool}} where {E <: Real}
    solutions, solved = CUDA.fill(E(NaN), size(rhs)), CUDA.zeros(Bool, size(rhs, 2))
    group_solve_kernel!(backend)(solutions, solved, CuArray(matrices), CuArray(rhs); ndrange = size(rhs, 2) * lanes, workgroupsize = lanes)
    KernelAbstractions.synchronize(backend)
    return Array(solutions), Array(solved)
end

"""`algorithm(E; overrides...)` with static unit weights in `N` coordinates and `GroupLU`: isbits, for a kernel."""
function group_algorithm(::Type{E}, N::Integer, overrides::NamedTuple)::PseudoArclength where {E <: Real}
    return algorithm(E; merge(overrides, (; metric = FixedWeights(SVector{N, E}(ntuple(_ -> one(E), N))), linear_solver = GroupLU()))...)
end

# The configuration the README tells users to launch on.
backend = CUDABackend(; always_inline = true)
println(CUDA.name(CUDA.device()), ", CUDA ", CUDA.runtime_version(), ", CUDA.jl ", pkgversion(CUDA), ", GPUCompiler ", pkgversion(GPUCompiler))

"""The CUDA parity cases: `parity_cases` and the 16-coordinate `wide_chain_case`."""
function cases(::Type{E})::Tuple where {E <: Real}
    return (parity_cases(E)..., wide_chain_case(E))
end

# The case's system and settings types specialize the kernel; the lane count is a launch value, so it shares the compile.
configs = [(E, case) for E in (Float32, Float64) for case in eachindex(cases(E))]
for (E, case) in configs[chosen_configs(ARGS, length(configs))]
    tolerance = sqrt(eps(E))
    system, start, direction, overrides, bound, limit, _ = cases(E)[case]
    @testset "CUDA $E, parity case $case: each lane count traces step for step as a Vector start, with no device allocation or recursion" begin
        N = length(start)
        settings = group_algorithm(E, N, overrides)
        host_points, host_refusals = recorded_trace(system, start, direction, algorithm(E; overrides...), E(1) / 4, bound, limit)
        taken = host_refusals .!= -2
        for lanes in (32, 256)
            points, refusals = CuArray(fill(E(NaN), N, limit, 1)), CuArray(fill(-2, limit, 1))
            launch() = group_trace_kernel!(backend)(points, refusals, CuArray(start[:, :]), CuArray(direction[:, :]), system, settings, E(1) / 4, bound, limit; ndrange = lanes, workgroupsize = lanes)
            # GPUCompiler compiles anew, and caches nothing, under an IR hook: so only the first lane count reads the IR.
            if lanes == 32
                seconds = @elapsed ir = device_ir(launch)
                @test occursin("define", ir) && !allocates(ir)
                @test call_cycle(ir) === nothing
            else
                seconds = @elapsed launch()
            end
            @printf("first launch, %s parity case %d, %d lanes: %.2f s\n", E, case, lanes, seconds)
            KernelAbstractions.synchronize(backend)
            @test Array(refusals)[:, 1] == host_refusals
            @test Array(points)[:, taken, 1] ≈ host_points[:, taken] atol = 10 * tolerance nans = true
        end
    end
end

# Orders past 32 give a lane several columns; 256 lanes leave most idle.
solve_chosen = isempty(ARGS) || ARGS == ["solve"]
for E in (Float32, Float64), order in (1, 7, 17, 40)
    solve_chosen || break
    @testset "CUDA $E group_solve!! of order $order: each lane count solves as one lane on the host" begin
        matrices, rhs = solve_systems(E, order)
        host = host_solves(matrices, rhs)
        @test all(last, host)
        for lanes in (32, 256)
            solutions, solved = device_solves(matrices, rhs, lanes)
            @test all(solved)
            @test solutions ≈ reduce(hcat, first.(host))
        end
    end
    # A singular matrix must fail the solve loud, never return a finite wrong solution.
    order in (1, 40) || continue
    @testset "CUDA $E group_solve!! of singular order $order: the host and each lane count fail every system" begin
        matrices, rhs = singular_systems(E, order)
        @test !any(last, host_solves(matrices, rhs))
        @test !any(lanes -> any(last(device_solves(matrices, rhs, lanes))), (32, 256))
    end
end

# A mutable trace with a dense factorization. JLArrays has no LU or QR, so a real GPU runs it.
dense_chosen = isempty(ARGS) || ARGS == ["dense"]
for E in (Float32, Float64)
    dense_chosen || break
    tolerance = sqrt(eps(E))
    @testset "CUDA $E: a mutable trace stays on the device and follows the CPU trace, bounded or not" begin
        for linear_solver in (LUFactorization(), QRFactorization()), bound in (nothing, Bound(2, E(3) / 4))
            # LU keeps the factors the orientation sign reads; QR makes the tracer factor `[J; tᵀ]` itself.
            settings = algorithm(E; linear_solver)
            host = unwrap(init(CurveProblem(Circle(one(E)), E[1, 0], E[0, 1]), settings; first_step = E(1) / 10))
            device = unwrap(init(CurveProblem(Circle(one(E)), CuArray(E[1, 0]), CuArray(E[0, 1])), settings; first_step = E(1) / 10))
            @test all(array -> array isa CuArray, (device.point, device.work.jacobian, device.work.bordered, device.linear.oriented, device.metric.weights))
            # The bound at y = 3/4 lies 0.85 of arc away, 9 steps of 0.1: the cap only stops a trace that never lands.
            limit = isnothing(bound) ? 8 : 20
            while device.steps < limit && (isnothing(bound) || host.point[bound.coordinate] != bound.value)
                host = accepted(host, bound).tracer
                device = accepted(device, bound).tracer
                @test Array(device.point) ≈ host.point rtol = 10 * tolerance
                @test device.orientation == host.orientation == 1
            end
            # The bound stops both traces on it, its value exact.
            @test isnothing(bound) || Array(device.point)[2] == host.point[2] == bound.value
            @test all(iszero, Array(device.linear.oriented)) == (linear_solver isa LUFactorization)
        end
    end

    @testset "CUDA $E: reinit!! starts a fresh tracer for GPU array storage" begin
        settings, first_step = algorithm(E), E(1) / 10
        old_problem = CurveProblem(Circle(E(2)), CuArray(E[2, 0]), CuArray(E[0, 1]))
        problem = CurveProblem(Circle(E(2)), CuArray(E[0, 2]), CuArray(E[-1, 0]))
        old = unwrap(init(old_problem, settings; first_step))
        restarted = unwrap(reinit!!(old, problem; first_step))
        @test Array(restarted.point) == E[0, 2]
        @test Array(old.point) == E[2, 0]
    end
end

# Float32 only: both GPUs run Float64 at 1/64 rate.
timing_chosen = isempty(ARGS) || ARGS == ["timing"]
timing_chosen && println("coordinates, lanes, games, steps per game, corrections per game, ms, µs per correction of one game, ns per correction over all games")
for N in (4, 10, 16)
    timing_chosen || break
    E, limit = Float32, 50
    settings = group_algorithm(E, N, (;))
    # One lane on the host first: a trace past `FLOATS` throws here, where a GPU reports only a bad address.
    memory, host_iterations, host_steps = GroupMemory(zeros(E, FLOATS), zeros(Int, 1), 1, 1, LoneLane()), [0], [0]
    host_trace() = chain_trace!(host_iterations, host_steps, memory, 1, chain_start(E, N, 2π)..., settings, E(1) / 20, limit)
    host_trace()
    host_seconds = minimum(_ -> @elapsed(host_trace()), 1:5)
    host_steps == [limit] || error(lazy"the host TanhChain trace in $N coordinates took $(only(host_steps)) of $limit steps")
    @printf(
        "host, %d coordinates, one lane: %.1f corrections, %.2f µs per correction, %d of %d floats\n", N,
        only(host_iterations), 1.0e6 * host_seconds / only(host_iterations), memory.cursor[1], FLOATS
    )
    for lanes in (32, 256), games in (1, 1024)
        pairs = [chain_start(E, N, 2π * game / games) for game in 1:games]
        starts, directions = CuArray(reduce(hcat, first.(pairs))), CuArray(reduce(hcat, last.(pairs)))
        iterations, steps = CUDA.zeros(Int, games), CUDA.zeros(Int, games)
        launch() = chain_kernel!(backend)(iterations, steps, starts, directions, settings, E(1) / 20, limit; ndrange = lanes * games, workgroupsize = lanes)
        if lanes == 32 && games == 1
            first_seconds = @elapsed ir = device_ir(launch)
            cycle = call_cycle(ir)
            occursin("define", ir) && !allocates(ir) && isnothing(cycle) || error(lazy"the chain kernel in $N coordinates allocates on the device or calls the cycle $cycle")
        else
            first_seconds = @elapsed launch()
        end
        KernelAbstractions.synchronize(backend)
        seconds = minimum(1:5) do _
            CUDA.@elapsed (launch(); KernelAbstractions.synchronize(backend))
        end
        device_steps = Array(steps)
        # A failed trace corrects less, so its timing would read fast.
        all(==(limit), device_steps) || error(lazy"TanhChain traces failed or stopped short of $limit steps in games $(findall(!=(limit), device_steps))")
        corrections = sum(Array(iterations))
        @printf(
            "%d, %d, %d, %.1f, %.1f, %.3f, %.2f, %.1f\n", N, lanes, games, sum(device_steps) / games, corrections / games,
            1.0e3 * seconds, 1.0e6 * seconds / (corrections / games), 1.0e9 * seconds / corrections
        )
        @printf("first launch, %d coordinates, %d lanes, %d games: %.2f s\n", N, lanes, games, first_seconds)
    end
end
