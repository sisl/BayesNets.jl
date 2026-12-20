"""
    StaticCPD(target, d)
    StaticCPD(target, parents, d)

Use the Distributions.jl distribution `d` for the node named `target`.
Omit `parents` for a root node. If parents are given, they are recorded in
the network, and calling the CPD returns `d` for every assignment of their values.
Sampling the target draws a value from `d` each time.
"""
mutable struct StaticCPD{D} <: CPD{D}
    target::NodeName
    parents::NodeNames
    d::D
end
StaticCPD(target::NodeName, d::Distribution) = StaticCPD(target, NodeName[], d)

name(cpd::StaticCPD) = cpd.target
parents(cpd::StaticCPD) = cpd.parents
(cpd::StaticCPD)(a::Assignment) = cpd.d # no update
(cpd::StaticCPD)() = (cpd)(Assignment()) # cpd()
(cpd::StaticCPD)(pair::Pair{NodeName}...) = (cpd)(Assignment(pair)) # cpd(:A=>1)

function Distributions.fit(::Type{StaticCPD{D}},
                           data::DataFrame,
                           target::NodeName,
                           parents::NodeNames=NodeName[],
                           ) where {D<:Distribution}

    d = fit(D, data[!,target])
    StaticCPD(target, parents, d)
end

nparams(cpd::StaticCPD) = paramcount(params(cpd.d))
