# Corset on GameTracing with no baseline: every rule must find nothing.

using Corset
using KernelAbstractions: CPU
using Moshi.Data: is_data_type, variant_fieldnames, variant_name, variants
using PathFollowing: PathFollowing
using Corset:
    Repository,
    Site,
    abstract_fields,
    abstract_locals,
    concrete_arguments,
    concrete_returns,
    fatou_sites,
    float64_sites,
    hidden_inputs,
    impure_anonymous_functions,
    inferred_methods,
    located_source,
    long_file_sites,
    misplaced_imports,
    missing_annotations,
    module_structs,
    nothing_returns,
    one_letter_sites,
    range_guards,
    repeated_prefix,
    repeated_statements,
    repository_sources,
    return_type_calls,
    struct_locations,
    struct_site,
    unmarked_effects,
    where_return_sites

# Corset classifies `Head{…}` by `Head` alone (`names_concrete_type`): a concrete struct head is concrete, whatever
# the parameters. `TraceResult{E}` (an ErrorTypes `Result`) is generic in `E`, with no
# abstract supertype to name instead; a rename would not change the head's kind.
const GENERIC_RESULTS = (
    "trace.jl trace_endpoint",
    "trace.jl reached_state",
    "trace.jl redrawn_trace",
    "trace.jl engine_endpoint",
    "path_following.jl engine_endpoint",
    "path_following.jl landed_endpoint",
    "path_following.jl verified_landing",
    "logit_solve.jl gambit_settings",
    "logit_solve.jl logit_solve_lambda",
    "logit_solve.jl settled_points",
    "logit_solve.jl branch_profiles",
    "logit_solve.jl last_profile",
    "logit_solve.jl logit_solve_branch",
    "logit_solve.jl logit_solve",
)
const SOURCE_DIRECTORIES = ("src", "test", "benchmark")

const BENCHMARK_FILES = [
    file
        for file in readdir(joinpath(pkgdir(GameTracing), "benchmark"); join = true)
        if endswith(file, ".jl")
]
const REPOSITORY = Repository(
    dirname(@__DIR__);
    baseline = joinpath(@__DIR__, "no_baseline.toml"),
)
const SOURCE_FILES = [
    file
        for file in readdir(joinpath(pkgdir(GameTracing), "src"); join = true)
        if endswith(file, ".jl")
]

include("inference_walk.jl")

"""The signatures `GameTracing`'s solver entry points compile, on two- and three-player games."""
function package_signatures()::Vector{Type}
    gains = [
        NormalFormGains(map(table -> Float32.(table), game))
            for game in (LOGITNASH_GAMES.matching_pennies, OVERSHOT_GAME)
    ]
    game = LogitGame(GAME, TARGET_PRECISION)
    settings = GameTracing.gambit_settings(Float32, GameTracing.GAMBIT_MAX_ACCEL; max_steps = STEP_BUDGET)
    seeds = Type[
        entry_signature(trace_endpoint, game, WIDTH, BifurcationKitSettings{Float32}(; max_steps = STEP_BUDGET)),
        entry_signature(trace_endpoint, game, WIDTH, PathFollowingSettings{Float32}(; max_steps = STEP_BUDGET)),
        (
            entry_signature(entry, gain; settings)
                for entry in (logit_solve, logit_solve_branch)
                for gain in gains
        )...,
        (entry_signature(logit_solve_lambda, gain, 2.0f0; settings) for gain in gains)...,
        entry_signature(
            logit_solve_lambda_batch, [static_game(map(single_precision, LOGITNASH_GAMES.matching_pennies))], 2.0f0;
            settings = batch_settings(Float32), backend = CPU(), workgroupsize = 1,
        ),
    ]
    return walked_signatures(seeds, GameTracing)
end

"""The signatures `ArmBenchmark.main` and the pitchfork benchmark compile."""
function benchmark_signatures()::Vector{Type}
    seeds = Type[
        entry_signature(ArmBenchmark.main, "arms.csv", "quick", devnull),
        entry_signature(
            ArmBenchmark.pitchfork_benchmark,
            "pitchfork.csv",
            devnull,
            1,
            ArmBenchmark.UNFOLDING_SEED,
        ),
    ]
    return walked_signatures(seeds, ArmBenchmark)
end

@testset "code rules find nothing" begin
    sources = Dict(file => located_source(file) for file in SOURCE_FILES)
    # The per-file syntax rules also read the arm benchmark; the module rules need it loaded as a module.
    syntax_sources = merge(
        sources,
        Dict(file => located_source(file) for file in BENCHMARK_FILES)
    )
    inferred = inferred_methods(GameTracing, package_signatures())
    structs = module_structs(GameTracing)
    locations = struct_locations(SOURCE_FILES)
    @testset "a function reads only its arguments and immutable constants" begin
        @test hidden_inputs(GameTracing) == Site[]
    end
    @testset "every local variable infers a concrete type" begin
        @test abstract_locals(REPOSITORY, inferred) == Site[]
    end
    @testset "a function that always returns nothing is named with a bang" begin
        @test unmarked_effects(REPOSITORY, inferred) == Site[]
    end
    @testset "no anonymous function captures more than plain immutable data" begin
        @test impure_anonymous_functions(GameTracing) == Site[]
    end
    @testset "struct fields are each concretely typed, none repeating a prefix" begin
        @test [
            struct_site(nameof(type), locations)
                for type in structs
                if !isempty(abstract_fields(type))
        ] ==
            Site[]
        @test [
            struct_site(nameof(type), locations)
                for type in structs
                if repeated_prefix(type) !== nothing
        ] ==
            Site[]
    end
    @testset "no result-type guessing, no file over the repository's line limit" begin
        @test [
            site
                for (file, located) in syntax_sources
                for site in return_type_calls(file, located)
        ] ==
            Site[]
        @test [site for file in SOURCE_FILES for site in long_file_sites(REPOSITORY, file)] == Site[]
    end
    @testset "every quantity computed for its whole domain" begin
        @test [
            site
                for (file, located) in syntax_sources
                for site in nothing_returns(file, located)
        ] ==
            Site[]
        @test [
            site
                for (file, located) in syntax_sources
                for site in range_guards(file, located)
        ] ==
            Site[]
    end
    @testset "no statement repeats an earlier one in the same block" begin
        @test [
            site
                for (file, located) in syntax_sources
                for site in repeated_statements(file, located)
        ] ==
            Site[]
    end
    @testset "no argument is annotated with a concrete container" begin
        @test [
            site
                for (file, located) in syntax_sources
                for site in concrete_arguments(file, located)
        ] ==
            Site[]
    end
    @testset "no result is annotated with a concrete type unless it is generic" begin
        @test [
            site
                for (file, located) in sources
                for site in concrete_returns(file, located, GameTracing)
                if site.key ∉ GENERIC_RESULTS
        ] ==
            Site[]
    end
    @testset "every function argument and result is annotated" begin
        @test [
            site
                for (file, located) in syntax_sources
                for site in missing_annotations(file, located)
        ] ==
            Site[]
    end
    checked = repository_sources(REPOSITORY, SOURCE_DIRECTORIES)
    @testset "no Float64 where Float32 is meant" begin
        @test [site for file in checked for site in float64_sites(file)] == Site[]
    end
    @testset "a short-form definition's `where` binds the method" begin
        @test [site for file in checked for site in where_return_sites(file)] == Site[]
    end
    @testset "no one-letter variable names" begin
        @test [site for file in checked for site in one_letter_sites(REPOSITORY, file)] ==
            Site[]
    end
    @testset "Fatou finds nothing" begin
        @test fatou_sites(REPOSITORY, SOURCE_DIRECTORIES) == Site[]
    end
    @testset "every import sits in the files that use it" begin
        @test misplaced_imports(REPOSITORY, SOURCE_DIRECTORIES) == Site[]
    end
end

"""The arm benchmark as a module, for the module rules; its script entry point does not run on load."""
module ArmBenchmark
    include(joinpath(@__DIR__, "..", "benchmark", "arms.jl"))
end

const ARMS_FILE = normpath(joinpath(@__DIR__, "..", "benchmark", "arms.jl"))

"""Whether `site` lies in the arm benchmark, which shares its module with the test helpers it includes."""
in_benchmark(site::Site)::Bool = normpath(site.file) == ARMS_FILE

@testset "the arm benchmark's module rules find nothing" begin
    # The quick scope and one pitchfork draw call every function the full runs do, so inference sees concrete argument types.
    ArmBenchmark.main(joinpath(mktempdir(), "arms.csv"), "quick", devnull)
    ArmBenchmark.pitchfork_benchmark(
        joinpath(mktempdir(), "pitchfork.csv"),
        devnull,
        1,
        ArmBenchmark.UNFOLDING_SEED,
    )
    inferred = inferred_methods(ArmBenchmark, benchmark_signatures())
    locations = struct_locations([ARMS_FILE])
    @test filter(in_benchmark, hidden_inputs(ArmBenchmark)) == Site[]
    @test filter(in_benchmark, abstract_locals(REPOSITORY, inferred)) == Site[]
    @test filter(in_benchmark, unmarked_effects(REPOSITORY, inferred)) == Site[]
    @test filter(in_benchmark, impure_anonymous_functions(ArmBenchmark)) == Site[]
    @test [
        struct_site(nameof(type), locations)
            for type in module_structs(ArmBenchmark)
            if parentmodule(type) === ArmBenchmark &&
            !isempty(abstract_fields(type)) &&
            haskey(locations, nameof(type))
    ] ==
        Site[]
    @test concrete_returns(ARMS_FILE, located_source(ARMS_FILE), ArmBenchmark) == Site[]
end

"""The parametric Moshi sums that `namespace` defines: the `Type` of each `@data` module in it that takes a parameter."""
function parametric_sums(namespace::Module)::AbstractVector
    held = [getglobal(namespace, name) for name in names(namespace; all = true) if isdefined(namespace, name)]
    return [data.Type for data in held if data isa Module && isdefined(data, :Type) && is_data_type(data.Type) && data.Type isa UnionAll]
end

@testset "every fieldless variant of a parametric Moshi sum is called with its parameter" begin
    # `X.V()` builds `X.Type{Union{}}`: it converts to `X.Type{E}`, but `==` and `isequal` with `X.V{E}()` are false.
    sums = [parametric_sums(GameTracing); parametric_sums(PathFollowing)]
    @test issubset([TraceCause.Type, EngineRecord.Type, PathFollowing.StepFailure.Type], sums)
    fieldless = [variant_name(variant) for sum_type in sums for variant in variants(sum_type) if isempty(variant_fieldnames(variant))]
    bare = Regex("\\.(" * join(fieldless, "|") * ")\\(\\)")
    @test occursin(bare, "EngineRecord.NoRecord()") && !occursin(bare, "EngineRecord.NoRecord{E}()")
    directories = joinpath.((pkgdir(GameTracing), pkgdir(PathFollowing)), "src")
    calls = [
        (file, line)
            for directory in directories
            for file in readdir(directory; join = true)
            if endswith(file, ".jl")
            for (line, text) in enumerate(eachline(file))
            if occursin(bare, text)
    ]
    @test calls == Tuple{String, Int}[]
end
