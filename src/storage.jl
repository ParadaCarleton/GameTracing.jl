using PathFollowing: PathFollowing, @into!!, GroupArray, GroupVector
using StaticArrays: SArray, setindex

"""
`array` with `entry` at `indices`: written in place into a mutable array, or a new static array (StaticArrays'
`setindex`). A group array (`GroupArray`) takes the entry from one lane between two barriers (`set_element!!`). Use the
returned array. GameTracing's static path never writes one element of a GPU array; PathFollowing's `set_element!!` does.
"""
@inline function set_entry!!(array::A, entry::Number, indices::Integer...)::A where {A <: AbstractArray}
    array[indices...] = entry
    return array
end

@inline function set_entry!!(array::A, entry::Number, indices::Integer...)::A where {A <: SArray}
    return setindex(array, entry, indices...)
end

@inline function set_entry!!(array::A, entry::Number, indices::Integer...)::A where {A <: GroupArray}
    return PathFollowing.set_element!!(array, LinearIndices(array)[indices...], entry)
end

"""
`vector` with `entry(index)` at each index in `range`: written in place into a mutable vector, or a new static vector.
A group vector (`GroupVector`) takes the run in one write between two barriers. Use the returned vector.
"""
@inline function set_run!!(vector::V, entry::F, range::AbstractUnitRange{<:Integer})::V where {V <: AbstractVector, F}
    for index in range
        vector = set_entry!!(vector, entry(index), index)
    end
    return vector
end

@inline function set_run!!(vector::V, entry::F, range::AbstractUnitRange{<:Integer})::V where {V <: GroupVector, F}
    @into!! view(vector, range) .= entry.(range)
    return vector
end

"""`array` set to zeros: in place for a mutable array, or a new static array. Use the returned array."""
@inline function zero!!(array::A)::A where {A <: AbstractArray}
    return fill!(array, zero(eltype(array)))
end

@inline function zero!!(array::A)::A where {A <: SArray}
    return zero(array)
end

"""`collection` with `item` at `index`: written into a vector, or a new tuple. Use the returned collection."""
@inline function with_item!!(collection::C, index::Integer, item::Any)::C where {C <: AbstractVector}
    collection[index] = item
    return collection
end

@inline function with_item!!(collection::C, index::Integer, item::Any)::C where {C <: Tuple}
    return setindex(collection, item, index)
end
