"""
    tracer, landed = land!!([memory, ]tracer, bound, max_steps)

Step `tracer` toward `bound` (`step!!`) until its point lies on it. Return the advanced tracer and a copy of the landed
point, or the `StepFailure` that ends the trace: a failed step's, or `TooManySteps` once the tracer has taken
`max_steps` accepted steps since `init`. The budget has no default: a closed curve that never meets the bound would
step around it forever. A negative budget throws an `ArgumentError`. A point on the bound lands at once. Use only the returned tracer. A tracer in group memory takes its
`GroupMemory` first, and its copy takes entries from that memory.
"""
function land!!(
        memory::M,
        tracer::T,
        bound::Bound{E},
        max_steps::Integer,
    )::Tuple{T, Result{viewed_type(M, V), StepFailure.Type{E}}} where {M <: TraceMemory, E <: Real, V <: StoredVector{E}, T <: Tracer{E, V}}
    (; tracer, failed, failure) = stepped_to_bound!!(memory, tracer, bound, max_steps)
    failed && return tracer, Err(failure)
    return tracer, Ok(copy(stored_view(memory, tracer.point)))
end

function land!!(
        tracer::T,
        bound::Bound{E},
        max_steps::Integer,
    )::Tuple{T, Result{V, StepFailure.Type{E}}} where {E <: Real, V <: AbstractVector{E}, T <: Tracer{E, V}}
    return land!!(nothing, tracer, bound, max_steps)
end

"""
Advance the tracer to the bound or the first failure.
Read `failure` when `failed` is true.
Return the failure directly so Julia 1.14 can compile the landing kernel.
"""
function stepped_to_bound!!(
        memory::M,
        tracer::T,
        bound::Bound{E},
        max_steps::Integer,
    )::NamedTuple{(:tracer, :failed, :failure), Tuple{T, Bool, StepFailure.Type{E}}} where {M <: TraceMemory, E <: Real, V <: StoredVector{E}, T <: Tracer{E, V}}
    check_memory(memory, tracer)
    checked_limit(:max_steps, max_steps)
    while !on_bound(bound, stored_view(memory, tracer.point))
        limit_reached(max_steps, tracer.steps) && return (; tracer, failed = true, failure = StepFailure.TooManySteps{E}())
        tracer, stepped = step!!(memory, tracer, bound)
        is_error(stepped) && return (; tracer, failed = true, failure = unwrap_error(stepped))
    end
    return (; tracer, failed = false, failure = StepFailure.TooManySteps{E}())
end

"""
    Landing(point, steps, step_length, failure)

How a `land_batch` trace ended, as a record that a device array holds inline: its last `point`, its accepted `steps`,
the step its tracer held (zero after a failure at the start), and `some(StepFailure)`, or `none` for a landing on the
bound. A Moshi sum is no isbits type, but it is stored inline with no pointer (`Base.allocatedinline`), so a device
array holds a `Landing` too. `landing_result` gives the `Result`.
"""
struct Landing{V <: StaticVector, E <: Real}
    point::V
    steps::Int
    step_length::E
    failure::Option{StepFailure.Type{E}}
end

"""`landing`'s landed point, or the `StepFailure` that ended its trace."""
function landing_result(landing::Landing{V, E})::Result{V, StepFailure.Type{E}} where {E <: Real, V <: StaticVector{<:Any, E}}
    # A `none` failure is a landing.
    is_error(landing.failure) && return Ok(landing.point)
    return Err(unwrap(landing.failure))
end

"""
    land_batch(problems, algorithm, first_steps, bound, max_steps; workgroupsize)

Trace each problem from its start to `bound` on the device that holds `problems`.
Use its first step from `first_steps` and its step budget from `max_steps`.
Return one `Landing` per problem on the same device after all traces finish.

Each start must be static (an `SVector`), with `linear_solver = StaticLU()`, and `algorithm` and the problems isbits.
On a device, launch one work item per problem and use `workgroupsize` work items per group.
On the CPU, use Julia threads to process up to `workgroupsize` problems per loop iteration.
If a CPU trace throws, the caller receives the thread's exception.

An exception in a work item aborts the whole launch, so the host checks the inputs first (`check_batch`). A device
cannot catch an exception, so a callback that throws in a work item still aborts the batch: `system!!`, `converged`,
`distance`, `accept` or a metric. So does a `system!!` that returns other array types at another point.
"""
function land_batch(
        problems::AbstractVector{<:CurveProblem{<:Any, V}},
        algorithm::PseudoArclength,
        first_steps::AbstractVector{E},
        bound::Bound{E},
        max_steps::Integer;
        workgroupsize::Integer,
    )::AbstractVector{Landing{V, E}} where {E <: Real, V <: SVector{<:Any, E}}
    check_batch(problems, algorithm, first_steps, bound, workgroupsize)
    budget = checked_limit(:max_steps, max_steps)
    landings = similar(problems, Landing{V, E})
    isempty(problems) && return landings
    run_landings!(KernelAbstractions.get_backend(problems), landings, problems, algorithm, first_steps, bound, budget, Int(workgroupsize))
    return landings
end

"""Land each of `problems` into `landings`, in one kernel launch on `backend`."""
function run_landings!(
        backend::KernelAbstractions.Backend,
        landings::AbstractVector,
        problems::AbstractVector,
        algorithm::PseudoArclength,
        first_steps::AbstractVector,
        bound::Bound,
        max_steps::Integer,
        workgroupsize::Integer,
    )::Nothing
    applicable(KernelAbstractions.synchronize, backend) ||
        throw(ArgumentError(lazy"$backend defines no KernelAbstractions.synchronize"))
    land_kernel!(backend, workgroupsize)(landings, problems, algorithm, first_steps, bound, max_steps; ndrange = length(problems))
    KernelAbstractions.synchronize(backend)
    return nothing
end

"""
Land each of `problems` into `landings` on Julia's threads. KernelAbstractions' CPU backend compiles a kernel as a GPU
does: it refuses recursion and arrays in arguments, and drops an exception's message.
"""
function run_landings!(
        ::KernelAbstractions.CPU,
        landings::AbstractVector,
        problems::AbstractVector,
        algorithm::PseudoArclength,
        first_steps::AbstractVector,
        bound::Bound,
        max_steps::Integer,
        workgroupsize::Integer,
    )::Nothing
    indices = eachindex(landings, problems, first_steps)
    last_position = lastindex(indices)
    Threads.@threads for chunk_start in firstindex(indices):workgroupsize:last_position
        chunk_end = chunk_start + min(workgroupsize - 1, last_position - chunk_start)
        for position in chunk_start:chunk_end
            index = indices[position]
            landings[index] = landed(problems[index], algorithm, first_steps[index], bound, max_steps)
        end
    end
    return nothing
end

"""
Throw on the host for any input of `land_batch` that would throw in a work item. `init` runs on the first problem,
which checks the settings' types and the metrics' and the solver's sizes for every problem, as all share one type.
"""
function check_batch(
        problems::AbstractVector{<:CurveProblem{<:Any, V}},
        algorithm::PseudoArclength,
        first_steps::AbstractVector{E},
        bound::Bound{E},
        workgroupsize::Integer,
    )::Nothing where {E <: Real, V <: SVector{<:Any, E}}
    count = length(problems)
    length(first_steps) == count || throw(DimensionMismatch(lazy"first_steps holds $(length(first_steps)) steps for $count problems"))
    isbits(algorithm) || throw(ArgumentError(lazy"land_batch needs an isbits algorithm; got a $(typeof(algorithm))"))
    workgroupsize > 0 || throw(ArgumentError(lazy"workgroupsize must be positive; got $workgroupsize"))
    1 <= bound.coordinate <= length(V) || throw(ArgumentError(lazy"the bound's coordinate must lie in 1:$(length(V)); got $(bound.coordinate)"))
    backend = KernelAbstractions.get_backend(problems)
    KernelAbstractions.get_backend(first_steps) == backend ||
        throw(ArgumentError(lazy"first_steps must lie on the problems' device, $backend; got $(KernelAbstractions.get_backend(first_steps))"))
    count == 0 && return nothing
    # One reduction on the device.
    mapreduce(valid_first_step, &, first_steps; init = true) || throw(ArgumentError("every first step must be positive and finite"))
    CommonSolve.init(element(problems, 1), algorithm; first_step = element(first_steps, 1))
    return nothing
end

@kernel function land_kernel!(
        landings::AbstractVector, @Const(problems::AbstractVector), algorithm::PseudoArclength,
        @Const(first_steps::AbstractVector), bound::Bound, max_steps::Integer,
    )
    index = @index(Global, Linear)
    landings[index] = landed(problems[index], algorithm, first_steps[index], bound, max_steps)
end

"""`problem` traced from its start to `bound` (`land!!`), as a `Landing`."""
function landed(
        problem::CurveProblem{<:Any, V},
        algorithm::PseudoArclength,
        first_step::E,
        bound::Bound{E},
        max_steps::Integer,
    )::Landing{V, E} where {E <: Real, V <: SVector{<:Any, E}}
    started = CommonSolve.init(problem, algorithm; first_step)
    # A trace that fails at its start holds no step.
    is_error(started) && return Landing(problem.start, 0, zero(E), some(unwrap_error(started)))
    (; tracer, failed, failure) = stepped_to_bound!!(nothing, unwrap(started), bound, max_steps)
    return Landing(tracer.point, tracer.steps, tracer.step_length, failed ? some(failure) : none(StepFailure.Type{E}))
end
