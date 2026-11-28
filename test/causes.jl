# Readers of a `TraceFailure`'s Moshi cause, for the tests and the benchmarks.

using Moshi.Data: isa_variant, variant_name

"""Whether `failure`'s cause is one of the `TraceCause` variants `variants`."""
function failed_as(failure::TraceFailure, variants::Type...)::Bool
    return any(variant -> isa_variant(failure.cause, variant), variants)
end

"""The enum `cause` holds: a `NoConvergence` limit, a `TraceStuck` reason, or another variant's stage."""
function cause_detail(cause::TraceCause.Type)::Enum
    isa_variant(cause, TraceCause.NoConvergence) && return cause.limit
    isa_variant(cause, TraceCause.TraceStuck) && return cause.reason
    return cause.stage
end

"""
The `StuckReason`s of a trace that met a floor on its steps: a predictor (`UnresolvedStep`) or an accepted point
(`UnmovedPoint`) that moved no coordinate past `min_step_ulps`, or a predictor under Gambit's minimum step
(`BelowMinStep`).
"""
const STEP_FLOOR_STOPS = (GameTracing.UnresolvedStep, GameTracing.UnmovedPoint, GameTracing.BelowMinStep)

"""Whether `failure` stuck at a floor on its steps (`STEP_FLOOR_STOPS`)."""
function stopped_at_step_floor(failure::TraceFailure)::Bool
    return failed_as(failure, TraceCause.TraceStuck) && failure.cause.reason in STEP_FLOOR_STOPS
end

"""`cause` as its variant and `cause_detail`, such as `TraceStuck(UnmovedPoint)`. It holds no stall, so it fits a CSV field."""
cause_label(cause::TraceCause.Type)::String = "$(variant_name(cause))($(cause_detail(cause)))"
