module SparseArraysExt

using SparseArrays, PatternVectors, LinearAlgebra

Base.BroadcastStyle(::PatternVectors.ArrayStylePatternVector, ::SparseArrays.HigherOrderFns.SparseVecStyle) = SparseArrays.HigherOrderFns.PromoteToSparse()
SparseArrays.HigherOrderFns.is_supported_sparse_broadcast(::PatternVectors.PatternVector, rest...) = SparseArrays.HigherOrderFns.is_supported_sparse_broadcast(rest...)

# SparseArrays defines dot(::AbstractVector, ::SparseVectorUnion) and the opposite order, as specific in the sparse
# argument as the dot of PatternVectors is in the other one (#25). The pairs are defined here and run SparseArrays'
# method: a sum over the stored entries only, with a scalar index of the PatternVector per entry.
const SparseVectorUnion = SparseArrays.SparseVectorUnion
LinearAlgebra.dot(x::PatternVector, y::SparseVectorUnion) = invoke(dot, Tuple{AbstractVector, SparseVectorUnion}, x, y)
LinearAlgebra.dot(x::SparseVectorUnion, y::PatternVector) = invoke(dot, Tuple{SparseVectorUnion, AbstractVector}, x, y)

end # module
