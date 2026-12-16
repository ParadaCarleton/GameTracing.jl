using BifurcationKit: BifurcationKit
using ErrorfreeArithmetic: two_hilo_diff, two_prod, two_sum
using LogExpFunctions: log1pmx
using PathFollowing: PathFollowing, @into!!, GroupVector
using StaticArrays: SVector, StaticVector
"""The gap of strategy `index` at a point `[w; λ]`: `w[index]`, or zero for the reference strategy, `index = 0`."""
function strategy_gap(point::AbstractVector{E}, index::Integer)::E where {E <: Real}
    return iszero(index) ? zero(E) : point[index]
end

"""
The logit of strategy `index` (0 for the reference) at a point `[w; λ]`, less its player's pivot's: `λ (wᵢ - w_pivot)`.
Past `floatmax` the gaps' difference becomes `λ wᵢ - λ w_pivot`, a sum of two terms of one sign.
"""
function centered_logit(point::AbstractVector{E}, index::Integer, pivot::Integer)::E where {E <: Real}
    precision, gap, pivot_gap = last(point), strategy_gap(point, index), strategy_gap(point, pivot)
    difference = gap - pivot_gap
    return isfinite(difference) ? precision * difference : precision * gap - precision * pivot_gap
end

"""
A player's pivot and log normalizer at a point `[w; λ]`, its logits `z = λ w[range]` against its reference. The pivot is
its most probable strategy: the index of its largest logit, or 0 for its reference. The pivot comes from the gaps `w`,
largest for `λ > 0` and smallest for `λ < 0`, so an overflowing product `λ wᵢ` cannot choose it. The normalizer is
`log Σ exp(zᵢ - z_pivot)` over its strategies and its reference (`centered_logit`). Each logit enters as `λ (wᵢ - w_pivot)`,
which keeps its relative accuracy at a large common logit. No centered logit is positive, so the normalizer is finite.
`log1p` of the other strategies' sum keeps its relative accuracy where that sum is under `eps`.
"""
function log_normalizer(point::AbstractVector{E}, range::UnitRange{Int})::Tuple{Int, E} where {E <: Real}
    pivot = strategy_pivot(point, range)
    total = iszero(pivot) ? zero(E) : exp(centered_logit(point, 0, pivot))
    for index in range
        total += index == pivot ? zero(E) : exp(centered_logit(point, index, pivot))
    end
    return (pivot, log1p(total))
end

"""A player's pivot at a point `[w; λ]`, its logits in `range`: the first largest gap, or 0 for its reference (`log_normalizer`)."""
function strategy_pivot(point::AbstractVector{E}, range::UnitRange{Int})::Integer where {E <: Real}
    pivot, direction = 0, sign(last(point))
    for index in range
        if direction * point[index] > direction * strategy_gap(point, pivot)
            pivot = index
        end
    end
    return pivot
end

"""The log probability of strategy `index` (0 for the reference) at a point `[w; λ]`, its player's `log_normalizer` `normalizer`."""
function log_probability(point::AbstractVector{E}, index::Integer, normalizer::Tuple{Int, E})::E where {E <: Real}
    return centered_logit(point, index, first(normalizer)) - last(normalizer)
end

"""The size `|λ| |wᵢ|` of strategy `index`'s logit (0 for the reference) at a point `[w; λ]` (`strategy_gap`)."""
function logit_size(point::AbstractVector{E}, index::Integer)::E where {E <: Real}
    return abs(last(point)) * abs(strategy_gap(point, index))
end

"""
The rounding scale of strategy `index`'s centered logit at a point `[w; λ]` (`centered_logit`), its player's pivot
`pivot`: `|zᵢ| + |z_pivot|` (`logit_size`), or zero for the pivot itself, whose centered logit is exactly zero.
"""
function centered_rounding(point::AbstractVector{E}, index::Integer, pivot::Integer)::E where {E <: Real}
    return index == pivot ? zero(E) : logit_size(point, index) + logit_size(point, pivot)
end

"""
The rounding scale of a player's log normalizer at a point `[w; λ]`, its logits in `range`, its `log_normalizer`
`normalizer`: the probability-weighted mean of its strategies' `centered_rounding`, the normalizer's first-order error.
"""
function normalizer_rounding(point::AbstractVector{E}, range::UnitRange{Int}, normalizer::Tuple{Int, E})::E where {E <: Real}
    pivot = first(normalizer)
    total = exp(log_probability(point, 0, normalizer)) * centered_rounding(point, 0, pivot)
    for index in range
        total += exp(log_probability(point, index, normalizer)) * centered_rounding(point, index, pivot)
    end
    return total
end

"""
Strategy `index`'s squared change in log probability from `from` to `to`, times `scale`, and the square of the part of
it past `relative` times its rounding scale, at the larger end. That scale is its `centered_rounding` plus its player's
`normalizer_rounding`. A NaN change or scale gives a NaN excess.
"""
@inline function strategy_correction(
        from::AbstractVector{E}, to::AbstractVector{E}, index::Integer, normalizers::NTuple{2, Tuple{Int, E}},
        roundings::NTuple{2, E}, relative::E, scale::E,
    )::NTuple{2, E} where {E <: Real}
    (from_normalizer, to_normalizer) = normalizers
    change = log_probability(to, index, to_normalizer) - log_probability(from, index, from_normalizer)
    size = max(
        centered_rounding(from, index, first(from_normalizer)) + first(roundings),
        centered_rounding(to, index, first(to_normalizer)) + last(roundings),
    )
    excess = scale * abs(change) - relative * size
    # `max` keeps a NaN excess, so a NaN never settles.
    return (change^2, max(excess, zero(E))^2)
end

"""
`(change, excess)` of a move from `from` to `to`, two points `[w; λ]`, in Gambit's norm (path.cc). `change` is the
root sum of squares of every strategy's change in log probability, over the players of `ranges` (`logit_ranges`).
`excess` is the root sum of squares of each strategy's change times `scale`, past its own rounding allowance
(`strategy_correction`). Each allowance is per strategy, so a large unchanged logit hides no other strategy's change.
"""
function log_probability_corrections(
        from::AbstractVector{E}, to::AbstractVector{E}, ranges::Any, relative::E, scale::E,
    )::NTuple{2, E} where {E <: Real}
    squared_change, squared_excess = zero(E), zero(E)
    for range in ranges
        normalizers = (log_normalizer(from, range), log_normalizer(to, range))
        roundings = (normalizer_rounding(from, range, first(normalizers)), normalizer_rounding(to, range, last(normalizers)))
        (change, excess) = strategy_correction(from, to, 0, normalizers, roundings, relative, scale)
        squared_change, squared_excess = squared_change + change, squared_excess + excess
        for index in range
            (change, excess) = strategy_correction(from, to, index, normalizers, roundings, relative, scale)
            squared_change, squared_excess = squared_change + change, squared_excess + excess
        end
    end
    return (sqrt(squared_change), sqrt(squared_excess))
end

"""Gambit's norm of the move from `from` to `to` over the players of `ranges`: `log_probability_corrections`' change."""
function log_probability_change(from::AbstractVector{E}, to::AbstractVector{E}, ranges::Any)::E where {E <: Real}
    return first(log_probability_corrections(from, to, ranges, zero(E), one(E)))
end

"""
    LogProbabilityChange(ranges, rounding)

Gambit's norm of a move between two points `[w; λ]` (path.cc), past `rounding` times each strategy's rounding scale:
`log_probability_corrections`' excess at scale one, over the players of `ranges` (`logit_ranges`). A move within
rounding counts zero, as in the settle test. Tuple ranges make it isbits.
"""
struct LogProbabilityChange{R, E <: Real} <: Function
    ranges::R
    rounding::E
end

function (change::LogProbabilityChange{R, E})(from::AbstractVector{E}, to::AbstractVector{E})::E where {R, E <: Real}
    return last(log_probability_corrections(from, to, change.ranges, change.rounding, one(E)))
end

"""
    GambitStepLength(ranges)

The length of a predictor `h [dw; dλ]` from a point `[w; λ]` in Gambit's coordinates `(log p, λ)` (path.cc), to first
order: `√(Σ (d log pₛ)² + dλ²)` over every strategy of the players of `ranges` (`logit_ranges`), each reference
strategy too. A logit moves `dz = λ dw + w dλ`, and `d log pₛ = dzₛ - Σₜ pₜ dzₜ` over its player's strategies. The moves
come from the tangent, so the length keeps its relative accuracy at a step far under the point's rounding. Each move
scales by `h` first and `hypot` sums the squares, so only a predictor far past any floor overflows. Tuple ranges make
it isbits. `gambit(from, to)` takes the predictor's move `to - from` from its two ends, as a linear predictor from
`from` lands at `to`; the move then keeps its relative accuracy only while it stays far over the point's rounding.
"""
struct GambitStepLength{R} <: Function
    ranges::R
end

function (gambit::GambitStepLength{R})(point::AbstractVector{E}, tangent::AbstractVector{E}, step_length::E)::E where {R, E <: Real}
    return gambit_length(gambit.ranges, point, (tangent, step_length))
end

function (gambit::GambitStepLength{R})(from::AbstractVector{E}, to::AbstractVector{E})::E where {R, E <: Real}
    return gambit_length(gambit.ranges, from, to)
end

"""
`GambitStepLength` over the players of `ranges` of a predictor from `point = [w; λ]`: a tuple `(tangent, step_length)`,
or the vector `[w; λ]` it lands at (`logit_move`, `precision_move`).
"""
function gambit_length(ranges::Any, point::AbstractVector{E}, predictor::Any)::E where {E <: Real}
    predictor_length = precision_move(point, predictor)
    for range in ranges
        normalizer = log_normalizer(point, range)
        # The reference strategy's logit is zero at every point, so its move is zero too.
        mean_move = zero(E)
        for index in range
            mean_move += exp(log_probability(point, index, normalizer)) * logit_move(point, predictor, index)
        end
        predictor_length = hypot(predictor_length, mean_move)
        for index in range
            predictor_length = hypot(predictor_length, logit_move(point, predictor, index) - mean_move)
        end
    end
    return predictor_length
end

"""The move `dz = λ (h dw) + w (h dλ)` of logit `index` from `point = [w; λ]` along the predictor `h` times `tangent`."""
function logit_move(point::AbstractVector{E}, predictor::Tuple{AbstractVector{E}, E}, index::Int)::E where {E <: Real}
    (tangent, step_length) = predictor
    return last(point) * (step_length * tangent[index]) + point[index] * (step_length * last(tangent))
end

"""The move `dz = λ Δw + w Δλ` of logit `index` from `point = [w; λ]` to the end `landing` of a linear predictor."""
function logit_move(point::AbstractVector{E}, landing::AbstractVector{E}, index::Int)::E where {E <: Real}
    return last(point) * (landing[index] - point[index]) + point[index] * (last(landing) - last(point))
end

"""The precision's move `|h dλ|` along the predictor `h` times `tangent`."""
function precision_move(::AbstractVector{E}, predictor::Tuple{AbstractVector{E}, E})::E where {E <: Real}
    (tangent, step_length) = predictor
    return abs(step_length * last(tangent))
end

"""The precision's move `|Δλ|` from `point` to the end `landing` of a linear predictor."""
function precision_move(point::AbstractVector{E}, landing::AbstractVector{E})::E where {E <: Real}
    return abs(last(landing) - last(point))
end

"""
One strategy's share `π_from (eᵈ - 1 - d)` of a player's KL, `d = log π_to - log π_from`, from the log probabilities
`from` and `to`. The shares sum to the KL as both distributions sum to one. Each share is second order in `d`, so the sum
keeps its relative accuracy at a small KL. Past `|d| = 1/2`, where `log1pmx` loses nothing to cancellation, the share is
`π_to - π_from (1 + d)`, which stays finite where `eᵈ` overflows. Where `π_from` rounds to 0, the share is `π_to`, its
limit as `π_from → 0`, also at an infinite `d`.
"""
function kl_share(from::E, to::E)::E where {E <: Real}
    probability, gap = exp(from), to - from
    if iszero(probability)
        return exp(to)
    elseif abs(gap) <= one(E) / 2
        return -probability * log1pmx(expm1(gap))
    end
    return exp(to) - probability * (one(E) + gap)
end

"""
`KL(π_from ‖ π_to)` of one player's mixed strategy, its logits `z = λ w[range]` at two points `[w; λ]`: the sum of each
strategy's `kl_share`, its reference's included, from log probabilities centered on each point's pivot (`log_normalizer`).
It keeps its relative accuracy at large common logits and stays finite where a probability rounds to 0.
It is finite while every log probability at `to`, a centered logit `λ (wᵢ - w_pivot)` less the normalizer, exceeds `-floatmax`.
"""
function player_kl(from::AbstractVector{E}, to::AbstractVector{E}, range::UnitRange{Int})::E where {E <: Real}
    from_normalizer, to_normalizer = log_normalizer(from, range), log_normalizer(to, range)
    total = kl_share(log_probability(from, 0, from_normalizer), log_probability(to, 0, to_normalizer))
    for index in range
        total += kl_share(log_probability(from, index, from_normalizer), log_probability(to, index, to_normalizer))
    end
    return total
end

"""The largest `player_kl` from `from` to `to`, two points `[w; λ]`, over the players of `ranges` (`logit_ranges`)."""
function largest_kl(ranges::Any, from::AbstractVector{E}, to::AbstractVector{E})::E where {E <: Real}
    # The search starts below every value, so a game of no players passes every limit.
    largest = typemin(E)
    for range in ranges
        largest = max(largest, player_kl(from, to, range))
    end
    return largest
end

"""
    FisherMetric(ranges, state_weight, precision_term, target_precision, palc_state_weight)

`FisherDistance` as an operator `M` on displacements `[Δw; Δλ]` at a point `[w; λ]`, the logits `z = λ w` of each
player in its range of `ranges` (`logit_ranges`), at PALC state weight `θ = palc_state_weight`:

`ΔxᵀMΔx = (state_weight Σₚ Δzₚᵀ Gₚ Δzₚ + (ω(λ) - (1 - θ)) Δλ²) / θ`, with `Δz = λ Δw + w Δλ`.

`Gₚ = diag(qₚ) - qₚqₚᵀ` is the Fisher information of player `p`'s mixed strategy in its logits, `qₚ` the probabilities
of its strategies past the reference: the Hessian of `log(1 + Σ exp zₚ)`. A player with one logit has `σ(z)σ(-z)`.
PALC adds `(1 - θ) Δλ²` itself, so its norm gives `Δλ²` the weight `ω(λ)`. `c(λ)` is `precision_term`'s weight toward
`target_precision` `P` (`precision_term_root`), and `ω(λ)` is `c(λ)` while `c(λ) ≥ c(P)`, up to `P` for the log term.
Past `P` the log term's `c(λ) - (1 - θ)` can turn negative, so `ω(λ)` is `c(λ) + (1 - θ) (1 - c(λ) / c(P))`
(`precision_dot_root`). The trace ends at `P`, so only its last point is past it. PathFollowing passes `θ = 1`, which
gives `ω = c`. `1 - θ` must lie under `c(P)`, or the constructor throws an `ArgumentError`.
`PathFollowing.frozen_metric` freezes `M` at a point (`FrozenFisher`).
"""
struct FisherMetric{R, E <: Real} <: PathFollowing.Metric
    ranges::R
    state_weight::E
    precision_term::PrecisionTerm
    target_precision::E
    palc_state_weight::E

    function FisherMetric(
            ranges::R,
            state_weight::E,
            precision_term::PrecisionTerm,
            target_precision::E,
            palc_state_weight::E,
        )::FisherMetric{R, E} where {R, E <: Real}
        denominator = weight_denominator(precision_term, target_precision, target_precision)
        if !(zero(E) < palc_state_weight <= one(E) && share_complement(palc_state_weight, denominator) > zero(E))
            smallest = precision_term_root(precision_term, target_precision, target_precision)
            throw(ArgumentError("PALC's state weight $palc_state_weight lies outside (1 - c(P), 1] for √c(P) = $smallest"))
        end
        return new{R, E}(ranges, state_weight, precision_term, target_precision, palc_state_weight)
    end
end

"""
    FrozenFisher(metric, point, probabilities, references, state_weight, palc_state_weight, root)

`metric` (`FisherMetric`) frozen at `point = [w; λ]`: each strategy's probability by its logit and each player's
reference probability. The products center each player's logit moves on its pivot's move, its most probable strategy
at `point` (`strategy_pivot`). A move common to every strategy but an extinct reference then keeps its Fisher length
`√p_ref`, which a raw `Σ qᵢΔzᵢ² - (Σ qᵢΔzᵢ)²` rounds away. The buffers follow `point`'s storage: mutable arrays change
in place, static ones make the state isbits, and group arrays store as handles (`freeze_metric!!`, `stored`).
`state_weight` and `palc_state_weight` are `metric`'s, and `root` holds `precision_dot_root` at `point` as its only
entry. The products read these values in `E` and `metric`'s ranges, nothing else.
"""
struct FrozenFisher{
        M <: FisherMetric,
        E <: Real,
        V <: PathFollowing.StoredVector{E},
        Q <: PathFollowing.StoredVector{E},
        R <: PathFollowing.StoredVector{E},
        O <: PathFollowing.StoredVector{E},
    }
    metric::M
    point::V
    probabilities::Q
    references::R
    state_weight::E
    palc_state_weight::E
    root::O
end

function PathFollowing.frozen_metric(metric::FisherMetric{R, E}, point::AbstractVector{E})::FrozenFisher{FisherMetric{R, E}, E} where {R, E <: Real}
    copied = copyto!(similar(point), point)
    probabilities, references = similar(copied, length(point) - 1), similar(copied, length(metric.ranges))
    (; state_weight, palc_state_weight) = metric
    frozen = FrozenFisher(metric, copied, probabilities, references, state_weight, palc_state_weight, similar(copied, 1))
    return PathFollowing.freeze_metric!!(frozen, point)
end

function PathFollowing.frozen_metric(
        metric::FisherMetric{R, E},
        point::StaticVector{P, E},
    )::FrozenFisher{FisherMetric{R, E}, E} where {N, R <: NTuple{N, UnitRange{Int}}, P, E <: Real}
    (; state_weight, palc_state_weight) = metric
    frozen = FrozenFisher(metric, SVector(point), zeros(SVector{P - 1, E}), zeros(SVector{N, E}), state_weight, palc_state_weight, zeros(SVector{1, E}))
    return PathFollowing.freeze_metric!!(frozen, point)
end

function PathFollowing.freeze_metric!!(frozen::F, point::AbstractVector{E})::F where {E <: Real, F <: FrozenFisher{<:FisherMetric, E}}
    (; metric) = frozen
    copied = @into!! frozen.point .= point
    probabilities, references = frozen_probabilities!!(frozen.probabilities, frozen.references, point, metric.ranges)
    root = @into!! frozen.root .= precision_dot_root(metric, last(point))
    return F(metric, copied, probabilities, references, frozen.state_weight, frozen.palc_state_weight, root)
end

"""
Group arrays change in place, so `frozen` itself, its arrays written, is the result. Rebuilt from the writes' results, each
array's place would be state of a GPU's trace loop: IRVModel's stay games then take 5% longer.
"""
function PathFollowing.freeze_metric!!(frozen::F, point::GroupVector{E})::F where {E <: Real, F <: FrozenFisher{<:FisherMetric, E, <:GroupVector{E}}}
    (; metric) = frozen
    @into!! frozen.point .= point
    frozen_probabilities!!(frozen.probabilities, frozen.references, point, metric.ranges)
    @into!! frozen.root .= precision_dot_root(metric, last(point))
    return frozen
end

"""
`probabilities` and `references` holding each strategy's probability by its logit and each player's reference probability
at a point `[w; λ]`, over the players of `ranges` (`logit_ranges`). This loop takes each `log_normalizer` once.
"""
function frozen_probabilities!!(
        probabilities::Q, references::R, point::AbstractVector{E}, ranges::Any,
    )::Tuple{Q, R} where {E <: Real, Q <: AbstractVector{E}, R <: AbstractVector{E}}
    for (player, range) in enumerate(ranges)
        normalizer = log_normalizer(point, range)
        for index in range
            probabilities = set_entry!!(probabilities, exp(log_probability(point, index, normalizer)), index)
        end
        references = set_entry!!(references, exp(log_probability(point, 0, normalizer)), player)
    end
    return (probabilities, references)
end

"""
Group arrays: one write per vector, between two barriers, for every player at once. Each entry's lane takes its own
player's `log_normalizer`: a player of `n` logits takes it `n` times, on parallel lanes.
"""
function frozen_probabilities!!(
        probabilities::Q, references::R, point::AbstractVector{E}, ranges::Any,
    )::Tuple{Q, R} where {E <: Real, Q <: GroupVector{E}, R <: GroupVector{E}}
    logits, players = eachindex(probabilities), eachindex(references)
    # A 1-tuple broadcasts as one entry: every lane reads the whole point and ranges.
    probabilities = @into!! probabilities .= strategy_probability.((point,), (ranges,), logit_player.((ranges,), logits), logits)
    references = @into!! references .= strategy_probability.((point,), (ranges,), players, 0)
    return (probabilities, references)
end

"""Player `player`'s probability of logit `index` (0 for its reference) at a point `[w; λ]`, over the players of `ranges`."""
function strategy_probability(point::AbstractVector{E}, ranges::Any, player::Integer, index::Integer)::E where {E <: Real}
    return exp(log_probability(point, index, log_normalizer(point, ranges[player])))
end

"""The player whose run of `ranges` (`logit_ranges`) holds logit `index`."""
function logit_player(ranges::Any, index::Integer)::Integer
    for (player, range) in enumerate(ranges)
        index in range && return player
    end
    throw(BoundsError(ranges, index))
end

function PathFollowing.stored(frozen::FrozenFisher{M, E})::FrozenFisher{M, E} where {M <: FisherMetric, E <: Real}
    return stored_fisher(PathFollowing.stored, frozen)
end

function PathFollowing.stored_view(memory::PathFollowing.GroupMemory, frozen::FrozenFisher{M, E})::FrozenFisher{M, E} where {M <: FisherMetric, E <: Real}
    return stored_fisher(Base.Fix1(PathFollowing.stored_view, memory), frozen)
end

"""`frozen` with `convert` applied to each buffer: their handles (`stored`), or their views (`stored_view`)."""
function stored_fisher(convert::Any, frozen::FrozenFisher{M, E})::FrozenFisher{M, E} where {M <: FisherMetric, E <: Real}
    (; metric, point, probabilities, references, state_weight, palc_state_weight, root) = frozen
    return FrozenFisher(metric, convert(point), convert(probabilities), convert(references), state_weight, palc_state_weight, convert(root))
end

"""
The root `√c(λ)` of the weight of `Δλ²` that `precision_term` gives at precision `precision` toward
`target_precision`: `TargetPrecisionTerm` `1 / P`, `LogPrecisionTerm` `1 / (1 + |λ|)`. Over `λ ∈ [0, P]` both are
smallest at `λ = P`. The root is positive for every finite `λ`; `c` itself underflows past `1 / √floatmin`.
"""
function precision_term_root(precision_term::PrecisionTerm, precision::E, target_precision::E)::E where {E <: Real}
    if precision_term == LogPrecisionTerm
        return inv(one(E) + abs(precision))
    end
    return inv(target_precision)
end

"""
`D` with `max(√c(λ), √c(P)) = 1 / D` at precision `precision` toward `target_precision` `P` (`precision_term_root`), as
the unevaluated sum `(high, low)`: `TargetPrecisionTerm` `P`, `LogPrecisionTerm` `1 + min(|λ|, P)` by `two_sum`.
"""
function weight_denominator(precision_term::PrecisionTerm, precision::E, target_precision::E)::NTuple{2, E} where {E <: Real}
    if precision_term == LogPrecisionTerm
        return two_sum(one(E), min(abs(precision), target_precision))
    end
    return (target_precision, zero(E))
end

"""
`1 - (1 - θ) D²` for `θ = palc_state_weight` and `D = high + low` (`weight_denominator`): one minus PALC's share of
the weight of `Δλ²`. Near a share of one, the subtraction cancels. Fast2Sum (`two_hilo_diff`, as `θ ≤ 1`) keeps the
rounding error of `1 - θ`, and FMA (`two_prod`) keeps the rounding error of each product. While `1 - θ ≤ 1 / D²`,
every product is finite and the result is within `eps |r| + 8 eps²` of the exact value `r`.
"""
function share_complement(palc_state_weight::E, (high, low)::NTuple{2, E})::E where {E <: Real}
    rest, rest_error = two_hilo_diff(one(E), palc_state_weight)
    partial, partial_error = two_prod(rest, high)
    share, product_error = two_prod(partial, high)
    share_error = product_error + (partial_error + rest_error * high + 2 * rest * low) * high
    return (one(E) - share) - share_error
end

"""
The root `√(ω(λ) - (1 - θ))` of the weight of `Δλ²` in `metric`'s dot at precision `precision`, before PALC's `θ`
divides it (`FisherMetric`).
While `c(λ) ≥ c(P)` the weight is `c(λ) - (1 - θ)`. Past `P` PALC's share shrinks with the log term, to
`(1 - θ) c(λ) / c(P)`. Both are `c(λ) (1 - (1 - θ) / max(c(λ), c(P)))`, whose root `√c(λ) √(1 - …)` is positive for
every finite `λ`, as `1 - θ < c(P)`. The products apply the root to each side, `(root Δλ) (root Δλ')`.
`share_complement` gives `1 - …` within `eps |1 - …| + 8 eps²`. While `1 - …` is far above `8 eps²`, and each side's
`root Δλ` and their product are normal floats, the dot's precision term keeps its relative accuracy.
"""
function precision_dot_root(metric::FisherMetric{<:Any, E}, precision::E)::E where {E <: Real}
    (; precision_term, target_precision, palc_state_weight) = metric
    root = precision_term_root(precision_term, precision, target_precision)
    return root * sqrt(share_complement(palc_state_weight, weight_denominator(precision_term, precision, target_precision)))
end

"""The logit move `Δzᵢ = λ Δwᵢ + wᵢ Δλ` of the displacement `vector = [Δw; Δλ]` at `frozen`'s point."""
function logit_move(frozen::FrozenFisher{<:FisherMetric, E}, vector::AbstractVector{E}, index::Integer)::E where {E <: Real}
    return last(frozen.point) * vector[index] + frozen.point[index] * last(vector)
end

"""`vector`'s logit move of the pivot `pivot` (`strategy_pivot`), zero for a reference pivot."""
function pivot_move(frozen::FrozenFisher{<:FisherMetric, E}, vector::AbstractVector{E}, pivot::Integer)::E where {E <: Real}
    return iszero(pivot) ? zero(E) : logit_move(frozen, vector, pivot)
end

"""
Player `player`'s mean logit move under its mixed strategy, less its pivot's move `pivot`: `Σ πᵢ (Δzᵢ - pivot)` over
its strategies in `range` and its reference, whose logit does not move.
"""
function centered_mean(
        frozen::FrozenFisher{<:FisherMetric, E},
        vector::AbstractVector{E},
        player::Integer,
        range::UnitRange{Int},
        pivot::E,
    )::E where {E <: Real}
    total = -frozen.references[player] * pivot
    for index in range
        total += frozen.probabilities[index] * (logit_move(frozen, vector, index) - pivot)
    end
    return total
end

"""
Player `player`'s `Δz_leftᵀ G Δz_right` in `range`: `Σ πᵢ dᵢ dᵢ'` over its strategies and its reference, each `d` a
logit move less the player's mean move, both measured from its pivot's move (`FrozenFisher`).
"""
function player_inner(
        frozen::FrozenFisher{<:FisherMetric, E},
        left::AbstractVector{E},
        right::AbstractVector{E},
        player::Integer,
        range::UnitRange{Int},
    )::E where {E <: Real}
    pivot = strategy_pivot(frozen.point, range)
    left_pivot, right_pivot = pivot_move(frozen, left, pivot), pivot_move(frozen, right, pivot)
    left_mean, right_mean = centered_mean(frozen, left, player, range, left_pivot), centered_mean(frozen, right, player, range, right_pivot)
    # The reference's move is zero: its deviation is `-(pivot + mean)` on each side.
    total = frozen.references[player] * (left_pivot + left_mean) * (right_pivot + right_mean)
    for index in range
        left_deviation = (logit_move(frozen, left, index) - left_pivot) - left_mean
        total += frozen.probabilities[index] * left_deviation * ((logit_move(frozen, right, index) - right_pivot) - right_mean)
    end
    return total
end

function PathFollowing.metric_inner(frozen::FrozenFisher{<:FisherMetric, E}, left::AbstractVector{E}, right::AbstractVector{E})::E where {E <: Real}
    total = zero(E)
    for (player, range) in enumerate(frozen.metric.ranges)
        total += player_inner(frozen, left, right, player, range)
    end
    (; state_weight, palc_state_weight) = frozen
    root = only(frozen.root)
    return (state_weight * total + (root * last(left)) * (root * last(right))) / palc_state_weight
end

"""
Player `player`'s block of `M v`, `gap_scale` times `(G J v)ᵢ = qᵢ dᵢ` (`d` as in `player_inner`), in `out[range]`
(`@into!!`), and its `Σᵢ wᵢ qᵢ dᵢ`. The deviations average to zero, so `Σᵢ qᵢ dᵢ` is the reference's `π_ref (pivot + mean)`. The
pivot's entry closes that sum over the other rounded entries, and the gaps enter less the pivot's gap. A common move
against an extinct reference then stays as small as its Fisher length, which rounded entries summed apart would bury.

The block's sum is within `eps ((n + L) Σᵢ |outᵢ| + |gap_scale| π_ref Σᵢ qᵢ (|λ Δwᵢ| + |wᵢ Δλ|))` of `M`'s, for `n`
strategies and `L` the largest `|log π|` among them. The first term is the entries' rounding and the second the logit
moves'. The bound holds under Higham's standard model `fl(x ∘ y) = (x ∘ y) (1 + δ)`: while every probability, product
and partial sum is a normal float or zero. Outside that domain, the function promises nothing. Entries of size `s`
hold no nonzero sum under about `eps s`, so a large differential move can sum to zero.
"""
function player_apply!!(
        out::V,
        frozen::FrozenFisher{<:FisherMetric, E},
        vector::AbstractVector{E},
        player::Integer,
        range::UnitRange{Int},
        gap_scale::E,
    )::Tuple{V, E} where {E <: Real, V <: AbstractVector{E}}
    pivot_index = strategy_pivot(frozen.point, range)
    pivot = pivot_move(frozen, vector, pivot_index)
    mean = centered_mean(frozen, vector, player, range, pivot)
    information, pivot_gap = frozen.references[player] * (pivot + mean), strategy_gap(frozen.point, pivot_index)
    pulled, others = pivot_gap * information, zero(E)
    for index in range
        if index != pivot_index
            share = frozen.probabilities[index] * ((logit_move(frozen, vector, index) - pivot) - mean)
            out = set_entry!!(out, gap_scale * share, index)
            others += out[index]
            pulled += (frozen.point[index] - pivot_gap) * share
        end
    end
    if !iszero(pivot_index)
        out = set_entry!!(out, gap_scale * information - others, pivot_index)
    end
    return out, pulled
end

# `M v = (state_weight Jᵀ G J v + (ω - (1 - θ)) Δλ e_λ) / θ` with `J = [λ I  w]`, one block per player (`player_apply!!`).
function PathFollowing.metric_apply!!(
        out::V,
        frozen::FrozenFisher{<:FisherMetric, E},
        vector::AbstractVector{E},
    )::V where {E <: Real, V <: AbstractVector{E}}
    (; state_weight, palc_state_weight) = frozen
    root = only(frozen.root)
    gap_scale = state_weight * last(frozen.point) / palc_state_weight
    pulled = zero(E)
    for (player, range) in enumerate(frozen.metric.ranges)
        out, player_pulled = player_apply!!(out, frozen, vector, player, range, gap_scale)
        pulled += player_pulled
    end
    return set_entry!!(out, (state_weight * pulled + root * (root * last(vector))) / palc_state_weight, lastindex(out))
end

"""
    MetricDot(frozen)

PALC's `dotθ.dot` over a frozen PathFollowing metric `frozen` (`PathFollowing.frozen_metric`): `leftᵀ M right`.
BifurcationKit freezes it again at each accepted point and at the start (`BifurcationKit.reweight!`), so a step's
predictor, corrector and tests use `M` at the point the step starts from.
"""
struct MetricDot{F}
    frozen::F
end

function (dot::MetricDot)(left::AbstractVector{E}, right::AbstractVector{E})::E where {E <: Real}
    return PathFollowing.metric_inner(dot.frozen, left, right)
end

function BifurcationKit.reweight!(dot::MetricDot, point::BifurcationKit.BorderedArray)::Bool
    PathFollowing.freeze_metric!!(dot.frozen, point.u)
    return true
end

"""
    MetricApply(frozen, buffer)

PALC's `dotθ.apply!` over the frozen metric `frozen` that `MetricDot` shares: `vector ← M vector` in place, through
`buffer`, a vector of the points' length and storage.
"""
struct MetricApply{F, E <: Real, V <: AbstractVector{E}}
    frozen::F
    buffer::V
end

function (apply::MetricApply{F, E})(vector::AbstractVector{E})::AbstractVector{E} where {F, E <: Real}
    copyto!(apply.buffer, vector)
    return PathFollowing.metric_apply!!(vector, apply.frozen, apply.buffer)
end

"""
PALC's `DotTheta` over the trace metric `metric` (`trace_metric`), frozen at `start`, a point `[w; λ]`, until PALC
freezes it at its own start (`MetricDot`, `MetricApply`).
"""
function metric_dot(metric::PathFollowing.Metric, start::AbstractVector{E})::BifurcationKit.DotTheta where {E <: Real}
    frozen = PathFollowing.frozen_metric(metric, start)
    buffer = copyto!(similar(start), start)
    return BifurcationKit.DotTheta(MetricDot(frozen), MetricApply{typeof(frozen), E, typeof(buffer)}(frozen, buffer))
end
