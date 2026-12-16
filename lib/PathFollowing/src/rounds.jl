"""
What a trace does with a round's system and bordered solve (`read_round!!`).

- `Starting`, `Turning`, `HalfTurning`: the solve gives a tangent, at the start, at the corrected point or at the half
  step's point.
- `Correcting`, `HalfCorrecting`, `Closing`: the solve gives a Newton correction, from the predictor, from the half
  predictor or from the second half step's predictor (`HalfStepCheck`).
- `Pinning`: the solve gives the correction of `pinned_correction!!`.
- `Finished`: the trace ends, for the reason in `Round`'s `stop`.

`Accepted`, `Refused` and `Predicting` pass within one round.
"""
@enum RoundStage::Int8 Starting Correcting Turning HalfCorrecting HalfTurning Closing Pinning Finished Accepted Refused Predicting

"""
Why a run of rounds ended (`Round`): `Started` with a tangent at the start, `Stepped` by one accepted step, `Landed` on
the bound, `Pinned` by a pinned correction there, or `Halted` short of the bound by the caller's `each_step`. The other
stops are failures, which `step_failure` gives as a `StepFailure`. A plain number, as a GPU loop cannot carry a Moshi sum.
"""
@enum RoundStop::Int8 Running Started Stepped Landed Pinned Halted StartNotFinite StartSingular StepsSpent PredictorUnresolved PredictorShort PointUnmoved RefusalsSpent

"""
Where a trace stands between two rounds.

- `stage`, `stop`: what the next round does, and why the rounds ended (`Running` until they do).
- `lands`, `taken`: whether the running attempt stops at the bound, and its predictor's length.
- `iteration`, `before`, `first_correction`, `contraction`: the running corrector's iterations, its last correction, its
  first, and the ratio of its second to its first.
- `attempt`: the last corrected point's `Attempt`, kept through its split check, or the last refusal.
- `refusals`, `last_refusal`: the step's refusals so far, and the last one.
- `corrections`: the corrector iterations of every accepted step since the rounds began.
"""
struct Round{E <: Real}
    stage::RoundStage
    stop::RoundStop
    lands::Bool
    taken::E
    iteration::Int
    before::E
    first_correction::E
    contraction::E
    attempt::Attempt{E}
    refusals::Int
    last_refusal::Refusal
    corrections::Int
end

"""The `Round` that opens a run of rounds at `stage`."""
function Round{E}(stage::RoundStage)::Round{E} where {E <: Real}
    return Round{E}(stage, Running, false, zero(E), 0, E(NaN32), E(NaN32), E(NaN32), refused(E, NoRefusal), 0, NoRefusal, 0)
end

"""`round` ended for `stop`."""
finished(round::Round, stop::RoundStop)::Round = setproperties(round, (; stage = Finished, stop))

"""`round` with its attempt refused for `refusal`, and the step `factor` its measurements gave (zero for none)."""
function refuse(round::Round{E}, refusal::Refusal, factor::E = zero(E))::Round{E} where {E <: Real}
    return setproperties(round, (; stage = Refused, attempt = refused(E, refusal, factor), last_refusal = refusal))
end

"""`round` at the corrector `stage`, before its first correction."""
function correcting(round::Round{E}, stage::RoundStage)::Round{E} where {E <: Real}
    return setproperties(round, (; stage, iteration = 0, before = E(NaN32), first_correction = E(NaN32), contraction = E(NaN32)))
end

"""Whether a round at `stage` solves for a tangent."""
seeks_tangent(stage::RoundStage)::Bool = stage == Starting || stage == Turning || stage == HalfTurning

"""Whether a round at `stage` reads a Newton correction of a step."""
seeks_correction(stage::RoundStage)::Bool = stage == Correcting || stage == HalfCorrecting || stage == Closing

"""End the rounds once the start has its tangent (`init`)."""
struct StartOnly end

"""End the rounds at the first accepted step (`step!!`)."""
struct OneStep end

"""
Step until the point lies on the bound, or `max_steps` accepted steps since `init` are spent (`nothing`: no budget).
`each_step(point, steps, accepted)` sees each accepted point, the steps so far and the `AcceptedStep`; its `false` short of
the bound ends the rounds `Halted`. With `pins`, one `pinned_correction!!` on the bound ends them.
"""
struct ToBound{F, N <: Union{Nothing, Int}}
    each_step::F
    max_steps::N
    pins::Bool
end

"""An `each_step` that lets every step go on."""
every_step(::AbstractVector, ::Integer, ::AcceptedStep)::Bool = true

"""
Run `tracer`'s rounds from `round` until one ends them, toward `bound` and under `goal` (`StartOnly`, `OneStep`, `ToBound`).
Each round evaluates the system once and solves one bordered system, whatever the trace's stage, then reads both. This is
the only loop of a trace. So traces that a GPU runs side by side, one per thread, evaluate their systems together: one that
needs another correction, a retry or a half step holds no other trace back. `work.iterate` and `work.row` hold the point
and the border row of the next round.

The functions a round calls are `@inline`: a call copies the whole `Tracer` in and out, which cost host traces of 3-player
games 10%. A trace calls each from one place, so inlining repeats no code.
`@noinline` keeps the loop its own function in GPU kernels. Inlined into a caller, it runs out of registers, and each bounds
check in it must leave every branch of that caller too: IRVModel's stay games of 2-11 players then take 11% longer.
"""
@noinline function run_rounds!!(
        memory::TraceMemory,
        tracer::T,
        round::Round{E},
        bound::Union{Nothing, Bound{E}},
        goal::Union{StartOnly, OneStep, ToBound},
    )::Tuple{T, Round{E}} where {E <: Real, T <: Tracer{E}}
    home = tracer
    while round.stage != Finished
        tracer, finite = evaluate!!(memory, tracer, stored_view(memory, tracer.work.iterate))
        solved = false
        if solves_round(memory, tracer, round.stage, finite)
            tracer, solved = solve_round!!(memory, tracer, round.stage)
        end
        tracer, round = read_round!!(memory, tracer, round, finite, solved, bound, goal)
        tracer = at_home(home, tracer)
    end
    return tracer, round
end

"""
Whether the round at `stage` solves its system. On the host, only where a stage reads the solution: never for a system that is
not `finite`, nor for the pinned correction of an exact root, whose Jacobian may be singular, as a host's solver may throw on
either. In group memory always: `GroupLU` takes any system, and a branch around the solve costs a GPU registers, so that
IRVModel's stay games take 2% longer.
"""
solves_round(::GroupMemory, ::Tracer, ::RoundStage, ::Bool)::Bool = true
function solves_round(::Nothing, tracer::Tracer, stage::RoundStage, finite::Bool)::Bool
    return finite && !(stage == Pinning && all(iszero, tracer.work.residual))
end

"""
`tracer` with the storage of `home`, the same trace before its rounds. Arrays in group memory never move, but the compiler
cannot see that through a call that returns its array. Without this, each array's place is state of a GPU's loop. The metrics
keep their new values: one can hold numbers beside its arrays.
"""
function at_home(::T, tracer::T)::T where {T <: Tracer}
    return tracer
end

@inline function at_home(home::T, tracer::T)::T where {E <: Real, T <: Tracer{E, GroupHandle{E, 1}}}
    (; point, tangent, work) = home
    return setproperties(tracer, (; point, tangent, work))
end

"""
Solve a round's bordered system into `work.candidate`, and say whether it succeeded: the tangent `t` with `row ⋅ t = 1`, or
the Newton correction of `[H(x); row ⋅ (x - x̂)] = 0`, `x̂` the predictor. A pinned correction holds its coordinate, so its
last entry is zero.
"""
@inline function solve_round!!(memory::TraceMemory, tracer::T, stage::RoundStage)::Tuple{T, Bool} where {E <: Real, T <: Tracer{E}}
    work = stored_view(memory, tracer.work)
    bordered = border!!(work.bordered, work.jacobian, work.row)
    rhs = if seeks_tangent(stage)
        unit!!(work.rhs, lastindex(work.rhs))
    else
        negated_stack!!(work.rhs, work.residual, stage == Pinning ? zero(E) : row_offset(work.row, work.predicted, work.iterate))
    end
    return bordered_solve!!(memory, tracer, stored(bordered), stored(rhs))
end

"""
Read a round's system, whether it is `finite`, and its solve, whether it `solved`, at the round's stage. Then set the next
round's iterate and border row. The shared stages follow the others, so traces of every stage meet there.
"""
@inline function read_round!!(
        memory::TraceMemory,
        tracer::T,
        round::Round{E},
        finite::Bool,
        solved::Bool,
        bound::Union{Nothing, Bound{E}},
        goal::Union{StartOnly, OneStep, ToBound},
    )::Tuple{T, Round{E}} where {E <: Real, T <: Tracer{E}}
    (; stage) = round
    if seeks_correction(stage)
        tracer, round = read_correction!!(memory, tracer, round, finite, solved, bound)
    elseif stage == Turning
        tracer, round = read_turn!!(memory, tracer, round, finite, solved)
    elseif stage == HalfTurning
        tracer, round = read_half_turn!!(memory, tracer, round, finite, solved, bound)
    elseif stage == Starting
        tracer, round = read_start!!(memory, tracer, round, finite, solved, bound, goal)
    else
        tracer, round = read_pin!!(memory, tracer, round, finite, solved)
    end
    if round.stage == Accepted
        tracer, round = read_accepted!!(memory, tracer, round, bound, goal)
    end
    if round.stage == Refused
        if stage == HalfCorrecting || stage == HalfTurning || stage == Closing
            tracer = restore_split!!(memory, tracer)
        end
        tracer, round = retry(tracer, round)
    end
    if round.stage == Predicting
        tracer, round = predict!!(memory, tracer, round, bound)
    end
    return tracer, round
end

"""The unit tangent and the orientation sign at the start, or the stop that fails the trace there."""
@inline function read_start!!(
        memory::TraceMemory, tracer::T, round::Round{E}, finite::Bool, solved::Bool, bound::Union{Nothing, Bound{E}}, goal::Union{StartOnly, OneStep, ToBound},
    )::Tuple{T, Round{E}} where {E <: Real, T <: Tracer{E}}
    finite || return tracer, finished(round, StartNotFinite)
    solved || return tracer, finished(round, StartSingular)
    viewed = Base.Fix1(stored_view, memory)
    candidate = viewed(tracer.work.candidate)
    @reset tracer.tangent = stored(@into!!(viewed(tracer.tangent) .= candidate ./ metric_norm(viewed(tracer.metric), candidate)))
    @reset tracer.orientation = orientation_sign!(tracer.linear, tracer.algorithm.orientation_check, viewed(tracer.work))
    return after_start!!(goal, memory, tracer, round, bound)
end

"""
One Newton correction of the corrector `round` runs, then the tests of its converged point: for a step's own corrector its
distance from the predictor, `bound` and `accept`. A half step that fails refuses the step as `SplitMismatch`.
"""
@inline function read_correction!!(
        memory::TraceMemory, tracer::T, round::Round{E}, finite::Bool, solved::Bool, bound::Union{Nothing, Bound{E}},
    )::Tuple{T, Round{E}} where {E <: Real, T <: Tracer{E}}
    (; algorithm) = tracer
    (; corrector, step_control) = algorithm
    viewed = Base.Fix1(stored_view, memory)
    halves = round.stage != Correcting
    finite || return tracer, refuse(round, halves ? SplitMismatch : NotFiniteResidual)
    solved || return tracer, refuse(round, halves ? SplitMismatch : SingularSystem)
    iteration = round.iteration + 1
    @reset tracer.work.previous = stored(@into!!(viewed(tracer.work.previous) .= viewed(tracer.work.iterate)))
    iterate = viewed(tracer.work.iterate)
    @reset tracer.work.iterate = stored(@into!!(iterate .= iterate .+ viewed(tracer.work.candidate)))
    previous, iterate = viewed(tracer.work.previous), viewed(tracer.work.iterate)
    correction = correction_length(memory, corrector.distance, tracer, previous, iterate)
    first_correction = iteration == 1 ? correction : round.first_correction
    contraction = iteration == 2 ? correction / first_correction : round.contraction
    # Negated so a NaN correction counts as diverging.
    diverges = iteration > 1 && !(correction <= corrector.contraction_limit * round.before)
    if diverges || !corrector.converged(previous, iterate, viewed(tracer.work.residual))
        diverges || iteration >= corrector.max_iterations ||
            return tracer, setproperties(round, (; iteration, before = correction, first_correction, contraction))
        halves && return tracer, refuse(round, SplitMismatch)
        return tracer, refuse(round, diverges ? Diverging : NotConverged, step_factor(step_control, contraction, first_correction, E(NaN32)))
    end
    round.stage == Closing && return read_split!!(memory, tracer, round)
    if !halves
        far_from_predictor(memory, tracer, round.taken) && return tracer, refuse(round, FarFromPredictor)
        tracer, past = past_bound!!(memory, tracer, bound, round.lands)
        past && return tracer, refuse(round, PastBound)
        algorithm.accept(viewed(tracer.point), viewed(tracer.work.predicted), viewed(tracer.work.iterate)) || return tracer, refuse(round, AcceptRefused)
        @reset round.attempt = Attempt{E}(NoRefusal, iteration, contraction, first_correction, E(NaN32), E(NaN32), Int8(0))
    end
    tracer = tangent_row!!(memory, tracer, viewed(tracer.tangent))
    return tracer, setproperties(round, (; stage = halves ? HalfTurning : Turning))
end

"""
The tangent at the corrected point: step control's factor, the orientation sign and, at the split check's trigger, the
first of two half steps (`half_step!!`).
"""
@inline function read_turn!!(memory::TraceMemory, tracer::T, round::Round{E}, finite::Bool, solved::Bool)::Tuple{T, Round{E}} where {E <: Real, T <: Tracer{E}}
    finite || return tracer, refuse(round, NotFiniteResidual)
    solved || return tracer, refuse(round, SingularSystem)
    (; algorithm) = tracer
    viewed = Base.Fix1(stored_view, memory)
    (; iterations, contraction, first_correction) = round.attempt
    orientation = orientation_sign!(tracer.linear, algorithm.orientation_check, viewed(tracer.work))
    turn = metric_angle(viewed(tracer.turn_metric), viewed(tracer.work.scratch), viewed(tracer.tangent), viewed(tracer.work.candidate))
    factor = step_factor(algorithm.step_control, contraction, first_correction, turn)
    factor > algorithm.step_control.refusal_factor && return tracer, refuse(round, TooFast, factor)
    flip_refused(algorithm.orientation_check, tracer.orientation, orientation) && return tracer, refuse(round, OrientationFlip)
    @reset round.attempt = Attempt{E}(NoRefusal, iterations, contraction, first_correction, turn, factor, orientation)
    split_fires(algorithm.split_check, factor) || return tracer, setproperties(round, (; stage = Accepted))
    return half_step!!(memory, tracer, round)
end

"""
Keep the corrected point, its tangent and its `previous` in the split arrays, and predict half of the step along the tangent.
The step's point is then checked from a second half step that ends on the step's own hyperplane (`HalfStepCheck`).
"""
@inline function half_step!!(memory::TraceMemory, tracer::T, round::Round{E})::Tuple{T, Round{E}} where {E <: Real, T <: Tracer{E}}
    viewed = Base.Fix1(stored_view, memory)
    @reset tracer.work.split_point = stored(@into!!(viewed(tracer.work.split_point) .= viewed(tracer.work.iterate)))
    @reset tracer.work.split_tangent = stored(@into!!(viewed(tracer.work.split_tangent) .= viewed(tracer.work.candidate)))
    @reset tracer.work.split_previous = stored(@into!!(viewed(tracer.work.split_previous) .= viewed(tracer.work.previous)))
    point, tangent = viewed(tracer.point), viewed(tracer.tangent)
    @reset tracer.work.predicted = stored(@into!!(viewed(tracer.work.predicted) .= point .+ (round.taken / 2) .* tangent))
    @reset tracer.work.row = stored(metric_apply!!(viewed(tracer.work.row), viewed(tracer.metric), tangent))
    return from_predictor!!(memory, tracer), correcting(round, HalfCorrecting)
end

"""The tangent at the half step's point: predict along it to the step's hyperplane (`to_hyperplane!!`)."""
@inline function read_half_turn!!(
        memory::TraceMemory, tracer::T, round::Round{E}, finite::Bool, solved::Bool, bound::Union{Nothing, Bound{E}},
    )::Tuple{T, Round{E}} where {E <: Real, T <: Tracer{E}}
    finite && solved || return tracer, refuse(round, SplitMismatch)
    tracer = round.lands ? to_hyperplane!!(memory, tracer, bound, round.taken) : to_hyperplane!!(memory, tracer, nothing, round.taken)
    return from_predictor!!(memory, tracer), correcting(round, Closing)
end

"""
The split check's verdict: the second half step must reach the corrected point within the check's tolerance, in `Newton`'s
`distance`. The corrected point, its tangent and its `previous` come back to their work arrays.
"""
function read_split!!(memory::TraceMemory, tracer::T, round::Round{E})::Tuple{T, Round{E}} where {E <: Real, T <: Tracer{E}}
    (; corrector, split_check) = tracer.algorithm
    viewed = Base.Fix1(stored_view, memory)
    # Negated so a NaN distance refuses.
    reached = correction_length(memory, corrector.distance, tracer, viewed(tracer.work.iterate), viewed(tracer.work.split_point)) <= split_tolerance(split_check, E)
    reached || return tracer, refuse(round, SplitMismatch)
    return restore_split!!(memory, tracer), setproperties(round, (; stage = Accepted))
end

"""Restore the full step's point, tangent and previous iterate after checking the half steps."""
@inline function restore_split!!(memory::TraceMemory, tracer::T)::T where {T <: Tracer}
    viewed = Base.Fix1(stored_view, memory)
    @reset tracer.work.iterate = stored(@into!!(viewed(tracer.work.iterate) .= viewed(tracer.work.split_point)))
    @reset tracer.work.candidate = stored(@into!!(viewed(tracer.work.candidate) .= viewed(tracer.work.split_tangent)))
    @reset tracer.work.previous = stored(@into!!(viewed(tracer.work.previous) .= viewed(tracer.work.split_previous)))
    return tracer
end

"""The distance in `E` that `check` allows between a step's point and its two half steps' point: zero without a check, which takes no half steps."""
function split_tolerance(::Nothing, ::Type{E})::E where {E <: Real}
    return zero(E)
end

function split_tolerance(check::HalfStepCheck{E}, ::Type{E})::E where {E <: Real}
    return check.tolerance
end

"""Move to the accepted point (`accept_point!!`), and go on as `goal` says. A point that moves nowhere ends the rounds."""
@inline function read_accepted!!(
        memory::TraceMemory, tracer::T, round::Round{E}, bound::Union{Nothing, Bound{E}}, goal::Union{StartOnly, OneStep, ToBound},
    )::Tuple{T, Round{E}} where {E <: Real, T <: Tracer{E}}
    viewed = Base.Fix1(stored_view, memory)
    # A predictor can move a coordinate near zero while the corrector puts it back; a landing moves onto the bound.
    !round.lands && unresolved(viewed(tracer.point), viewed(tracer.work.iterate), tracer.algorithm.min_step_ulps) && return tracer, finished(round, PointUnmoved)
    tracer = accept_point!!(memory, tracer, round.attempt, round.taken)
    @reset round.corrections = round.corrections + round.attempt.iterations
    return after_step!!(goal, memory, tracer, round, bound)
end

"""Shrink the predictor of a refused attempt, cut or not, or end the rounds: past `max_refusals`, or at no shorter a step."""
@inline function retry(tracer::T, round::Round{E})::Tuple{T, Round{E}} where {E <: Real, T <: Tracer{E}}
    (; algorithm) = tracer
    (; refusals, taken, attempt) = round
    @reset round.refusals = refusals + 1
    # This refusal is one past a budget the earlier refusals reached.
    limit_reached(algorithm.max_refusals, refusals) && return tracer, finished(round, RefusalsSpent)
    # An infinite factor shrinks like an unmeasured one.
    shrink = inv(algorithm.step_control.shrink)
    @reset tracer.step_length = taken / ifelse(isfinite(attempt.factor), max(attempt.factor, shrink), shrink)
    # A retry that rounds back to the refused length would repeat it: the step is below resolution.
    return tracer, tracer.step_length < taken ? setproperties(round, (; stage = Predicting)) : finished(round, PredictorUnresolved)
end

"""Predict `tracer.step_length` along the tangent, cut at `bound`, or end the rounds at a predictor too short to take."""
@inline function predict!!(memory::TraceMemory, tracer::T, round::Round{E}, bound::Union{Nothing, Bound{E}})::Tuple{T, Round{E}} where {E <: Real, T <: Tracer{E}}
    (; algorithm) = tracer
    viewed = Base.Fix1(stored_view, memory)
    point, tangent = viewed(tracer.point), viewed(tracer.tangent)
    @reset tracer.work.predicted = stored(@into!!(viewed(tracer.work.predicted) .= point .+ tracer.step_length .* tangent))
    # Checked before the cut: a cut predictor lands on the bound, so its length shows no stagnation.
    unresolved(point, viewed(tracer.work.predicted), algorithm.min_step_ulps) && return tracer, finished(round, PredictorUnresolved)
    short_step(algorithm.min_step, point, tangent, tracer.step_length) && return tracer, finished(round, PredictorShort)
    lands, taken = reaches(bound, point, viewed(tracer.work.predicted)), tracer.step_length
    if lands
        tracer, taken = cut_predictor!!(memory, tracer, bound)
    else
        @reset tracer.work.row = stored(metric_apply!!(viewed(tracer.work.row), viewed(tracer.metric), tangent))
    end
    return from_predictor!!(memory, tracer), correcting(setproperties(round, (; lands, taken)), Correcting)
end

"""`tracer` with the predictor as the next round's iterate."""
function from_predictor!!(memory::TraceMemory, tracer::T)::T where {T <: Tracer}
    viewed = Base.Fix1(stored_view, memory)
    @reset tracer.work.iterate = stored(@into!!(viewed(tracer.work.iterate) .= viewed(tracer.work.predicted)))
    return tracer
end

"""`tracer` with the border row of a tangent near `previous`: `M previous` with `M` the turn metric, so `⟨t, previous⟩` is one, positive."""
function tangent_row!!(memory::TraceMemory, tracer::T, previous::AbstractVector{E})::T where {E <: Real, T <: Tracer{E}}
    viewed = Base.Fix1(stored_view, memory)
    @reset tracer.work.row = stored(metric_apply!!(viewed(tracer.work.row), viewed(tracer.turn_metric), previous))
    return tracer
end

"""The pinned correction's iterate, `point + Δ`, or its refusal in `round.attempt`. Where `H` is exactly zero, the point stays."""
@inline function read_pin!!(memory::TraceMemory, tracer::T, round::Round{E}, finite::Bool, solved::Bool)::Tuple{T, Round{E}} where {E <: Real, T <: Tracer{E}}
    viewed = Base.Fix1(stored_view, memory)
    finite || return tracer, pinned(round, NotFiniteResidual)
    all(iszero, viewed(tracer.work.residual)) && return tracer, pinned(round, NoRefusal)
    solved || return tracer, pinned(round, SingularSystem)
    @reset tracer.work.iterate = stored(@into!!(viewed(tracer.work.iterate) .= viewed(tracer.point) .+ viewed(tracer.work.candidate)))
    return tracer, pinned(round, NoRefusal)
end

"""End the run after pinning, with the correction's refusal."""
function pinned(round::Round{E}, refusal::Refusal)::Round{E} where {E <: Real}
    return finished(setproperties(round, (; attempt = refused(E, refusal))), Pinned)
end

"""`tracer` ready for a round at `Pinning`: its point as the iterate, the unit vector along `coordinate` as the border row."""
function pin!!(memory::TraceMemory, tracer::T, coordinate::Integer)::T where {T <: Tracer}
    viewed = Base.Fix1(stored_view, memory)
    @reset tracer.work.iterate = stored(@into!!(viewed(tracer.work.iterate) .= viewed(tracer.point)))
    @reset tracer.work.row = stored(unit!!(viewed(tracer.work.row), coordinate))
    return tracer
end

"""The trace after the start's tangent, as `goal` says: ended, at the first predictor, or at the bound's pinned correction."""
function after_start!!(::Union{StartOnly, OneStep}, ::TraceMemory, tracer::T, round::Round{E}, ::Union{Nothing, Bound{E}})::Tuple{T, Round{E}} where {E <: Real, T <: Tracer{E}}
    return tracer, finished(round, Started)
end

function after_start!!(goal::ToBound, memory::TraceMemory, tracer::T, round::Round{E}, bound::Bound{E})::Tuple{T, Round{E}} where {E <: Real, T <: Tracer{E}}
    on_bound(bound, stored_view(memory, tracer.point)) && return arrived!!(goal, memory, tracer, round, bound)
    return tracer, next_step(goal, tracer, round)
end

"""The trace on its bound: ended, or at the pinned correction there."""
function arrived!!(goal::ToBound, memory::TraceMemory, tracer::T, round::Round{E}, bound::Bound{E})::Tuple{T, Round{E}} where {E <: Real, T <: Tracer{E}}
    goal.pins || return tracer, finished(round, Landed)
    return pin!!(memory, tracer, bound.coordinate), setproperties(round, (; stage = Pinning))
end

"""`round` before a new step, or ended once `goal`'s step budget is spent."""
function next_step(goal::ToBound, tracer::Tracer, round::Round)::Round
    limit_reached(goal.max_steps, tracer.steps) && return finished(round, StepsSpent)
    return setproperties(round, (; stage = Predicting, refusals = 0, last_refusal = NoRefusal))
end

"""The trace after an accepted step, as `goal` says: ended, at the next step's predictor, or at the bound's pinned correction."""
function after_step!!(::Union{StartOnly, OneStep}, ::TraceMemory, tracer::T, round::Round{E}, ::Union{Nothing, Bound{E}})::Tuple{T, Round{E}} where {E <: Real, T <: Tracer{E}}
    return tracer, finished(round, Stepped)
end

function after_step!!(goal::ToBound, memory::TraceMemory, tracer::T, round::Round{E}, bound::Bound{E})::Tuple{T, Round{E}} where {E <: Real, T <: Tracer{E}}
    point = stored_view(memory, tracer.point)
    goes_on = goal.each_step(point, tracer.steps, accepted_step(round))
    on_bound(bound, point) && return arrived!!(goal, memory, tracer, round, bound)
    return tracer, goes_on ? next_step(goal, tracer, round) : finished(round, Halted)
end

"""The `AcceptedStep` of `round`'s accepted attempt."""
function accepted_step(round::Round{E})::AcceptedStep{E} where {E <: Real}
    (; attempt, taken, refusals) = round
    return AcceptedStep(taken, attempt.iterations, refusals, attempt.contraction, attempt.first_correction, attempt.turn)
end

"""Whether `round` ended in a failure, which `step_failure` gives."""
step_failed(round::Round)::Bool = round.stop >= StartNotFinite

"""The `StepFailure` that ended `round`. Read it only when `step_failed(round)`."""
function step_failure(round::Round{E})::StepFailure.Type{E} where {E <: Real}
    (; stop, last_refusal, refusals, taken) = round
    stop == StartNotFinite && return StepFailure.NotFiniteStart{E}()
    stop == StartSingular && return StepFailure.SingularStart{E}()
    stop == StepsSpent && return StepFailure.TooManySteps{E}()
    stop == PredictorUnresolved && return StepFailure.Unresolved{E}(last_refusal, refusals)
    stop == PredictorShort && return StepFailure.ShortStep{E}(last_refusal, refusals)
    stop == PointUnmoved && return StepFailure.Unmoved{E}(last_refusal, refusals)
    # Constant message: a GPU cannot build an interpolated one.
    stop == RefusalsSpent || throw(ArgumentError("the rounds ended without a failure"))
    return StepFailure.TooManyRefusals(last_refusal, taken, refusals)
end

"""
    tracer, round = trace!!(memory, tracer, bound, max_steps, each_step; pins)

Run a started `tracer` to `bound` in one loop (`run_rounds!!`), and say how it ended in a `Round`: `stop` is `Landed`, or
`Pinned` after a pinned correction on the bound (`pins`), whose refusal is `round.attempt.refusal`; `Halted`; or a failure
(`step_failed`, `step_failure`). `corrections` counts the accepted steps' corrector iterations. A point on the bound ends at once.
`each_step(point, steps, accepted)` sees each accepted point, and its `false` short of the bound halts the trace.
`max_steps` counts the steps since `init`, and `nothing` sets no budget. Use only the returned tracer.
`F` makes Julia specialize on `each_step`: it does not for a function that a method only passes on.
"""
function trace!!(memory::TraceMemory, tracer::T, bound::Bound{E}, max_steps::Union{Nothing, Integer}, each_step::F; pins::Bool)::Tuple{T, Round{E}} where {E <: Real, T <: Tracer{E}, F}
    check_memory(memory, tracer)
    goal = ToBound(each_step, checked_limit(:max_steps, max_steps), pins)
    tracer, round = after_start!!(goal, memory, tracer, Round{E}(Starting), bound)
    if round.stage == Predicting
        tracer, round = predict!!(memory, tracer, round, bound)
    end
    return run_rounds!!(memory, tracer, round, bound, goal)
end

"""
    tracer, round = trace!!(problem, algorithm, bound, max_steps, each_step; first_step, pins[, previous])

`init` of `problem`, then `trace!!` to `bound`, as one loop: the start's round is the loop's first. A start that fails ends
the rounds `StartNotFinite` or `StartSingular`, and its tracer has no tangent. `previous`, the tracer of an earlier trace of
the same algorithm and problem type, lends its arrays (`reinit!!`).
"""
function trace!!(
        problem::CurveProblem{S, V},
        algorithm::PseudoArclength,
        bound::Bound{E},
        max_steps::Union{Nothing, Integer},
        each_step::F;
        first_step::Real,
        pins::Bool,
        previous::Union{Nothing, Tracer{E}} = nothing,
    )::Tuple{Tracer{E}, Round{E}} where {S, E <: Real, V <: AbstractVector{E}, F}
    isnothing(previous) || previous.algorithm === algorithm ||
        throw(ArgumentError("the previous tracer uses another algorithm"))
    goal = ToBound(each_step, checked_limit(:max_steps, max_steps), pins)
    tracer = isnothing(previous) ? unstarted(problem, algorithm; first_step) : unstarted!!(previous, problem; first_step)
    return run_rounds!!(group_memory(problem.start), tracer, Round{E}(Starting), bound, goal)
end
