# Checks of a kernel's device code, for PathFollowing's CUDA script and GameTracing's. The includer loads CUDA.

"""The device code of `launch()`, as LLVM IR of every kernel it compiles."""
function device_ir(launch::Function)::String
    buffer = IOBuffer()
    CUDA.@device_code_llvm io = buffer dump_module = true launch()
    return String(take!(buffer))
end

"""Whether `ir` calls an allocator: the GC pool, `malloc`, or CUDA's device heap."""
allocates(ir::AbstractString)::Bool = any(name -> occursin(name, ir), ("gpu_gc_pool_alloc", "gpu_malloc", "@malloc"))
