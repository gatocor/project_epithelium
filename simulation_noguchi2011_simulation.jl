using Pkg
Pkg.activate(".")

using CellBasedModels
using JSON
using Random
using DifferentialEquations
using Accessors
using BenchmarkTools
using KernelAbstractions
using Atomix: @atomic
using CUDA
backend = CUDA.has_cuda() ? CUDA.CUDABackend() : CPU()

using CairoMakie; color = (:lightblue, 0.10)
# using GLMakie; color = (:lightblue, 1.00)

Random.seed!(0)

# Check if GLMakie is being used for interactive display

using ProjectEpithelium
using ProjectEpithelium.Noguchi2011: parametersBase, agent, plot_test, Noguchi2011Integrator

parameters = deepcopy(parametersBase)

folder = "Noguchi2011_simulation"

include("cellDistributions.jl")
include("auxiliarPlot.jl")
include("auxiliarEvolve.jl")

# Overwritte default parameters ################################################################################################################################################

parameters = @set parameters.DG = 0.1 * sqrt(2 * parameters.kbT * parameters.ζG)
parameters = @set parameters.Dr = 0.1 * sqrt(2 * parameters.kbT * parameters.ζr)
parameters = @set parameters.dt = 0.0001

# Initialization
N = 2000
x, y, z = randBox(N, boxsize=(parameters.Lx, parameters.Ly, parameters.Lz), r=parameters.r)
x .-= parameters.Lx/2
y .-= parameters.Ly/2
z .-= parameters.Lz/2
px = randn(N); py = randn(N); pz = randn(N)
px = px ./ sqrt.(px.^2 + py.^2 + pz.^2)
py = py ./ sqrt.(px.^2 + py.^2 + pz.^2)
pz = pz ./ sqrt.(px.^2 + py.^2 + pz.^2)

# Integrator
integrator_alg = EM()#Noguchi2011Integrator(1.0, 1.0, 1.0, 1.0, 1.0);# EM(), EulerHeun(), SRI(), 
custom_integrator = integrator_alg isa Noguchi2011Integrator

# Print
NSteps = 2000
NPrint = 10
NPlot = 10 # for style=:snapshots

# Image
make_gif = true
azimuth = 0.0
elevation = 0.0
imgSize = (800, 800)
gifDuration = 10.0 # Total GIF duration in seconds
plane_z = nothing
plane_size = nothing
verbose=true

# Plot test
plot_test(parameters, string("results/", folder, "/test/"))

# Results directories
evolve(
    folder, 
    (parameters, custom_integrator),
    (x=x, y=y, z=z, px=px, py=py, pz=pz),
    NSteps; 
    make_gif=make_gif, 
    gifDuration=gifDuration, 
    imgSize=imgSize, 
    azimuth=azimuth, 
    elevation=elevation, 
    color=color, 
    plane_z=plane_z, 
    plane_size=plane_size,
    verbose=verbose
)