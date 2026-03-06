module ProjectEpithelium

# Include all models

#Version extended
# include("modelNoguchi2011.jl")
# using .Noguchi2011
# export Noguchi2011

# Version full symbolic
include("modelNoguchi2011.jl")
using .Noguchi2011
export Noguchi2011

include("modelNoguchi2011Bilayer.jl")
using .Noguchi2011Bilayer
export Noguchi2011Bilayer

include("modelRingTension.jl")
using .RingTension
export RingTension

include("modelHelfrich.jl")
using .Helfrich
export Helfrich

include("modelEpithelial.jl")
using .Epithelial
export Epithelial

end
