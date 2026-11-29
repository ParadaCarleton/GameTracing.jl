# GameTracing

Homotopy continuation for logit quantal response equilibria. `trace_endpoint` follows a logit game's branch from
zero precision (infinite temperature), where the only equilibrium is the flat one, up to a target precision. It crosses
folds by pseudo-arclength continuation, on BifurcationKit (`BifurcationKitSettings`) or on lib/PathFollowing
(`PathFollowingSettings`). Only BifurcationKit redraws the game mid-trace.

`endpoint_record!!(game, flat, plan)` runs PathFollowing's trace and endpoint check on the storage of `flat`. It returns
an `EndpointRecord`, which holds no array, so a GPU array holds it. `traced_result` gives the `TraceResult` of
`trace_endpoint`. Make the `EndpointPlan` from `PathFollowingSettings` with `linear_solver = PathFollowing.GroupLU()`
and a pass whose `logit_ranges` are `EqualRanges`. Then the plan is isbits, and its type holds no player count. Give a
`GroupVector` `flat` to trace on a whole GPU workgroup. One compile then serves every player count.
`test/cuda/runtests.jl` runs the GPU check and timings.
