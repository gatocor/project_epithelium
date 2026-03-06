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

# using GLMakie; color = (:lightblue, 1.00)

Random.seed!(0)

# Check if GLMakie is being used for interactive display

using ProjectEpithelium
using ProjectEpithelium.RingTension: parametersBase, agent, plot_test

parameters = deepcopy(parametersBase)

folder = replace(splitext(basename(@__FILE__))[1], "simulation_" => "")

include("cellDistributions.jl")
include("auxiliarPlot.jl")
include("auxiliarEvolve.jl")

# Overwritte default parameters ################################################################################################################################################

parameters = @set parameters.DG = 0.0 * sqrt(2 * parameters.kbT * parameters.ζG)
parameters = @set parameters.Dr = 0.0 * sqrt(2 * parameters.kbT * parameters.ζr)
parameters = @set parameters.dt = 0.005

parameters = @set parameters.ε = 0.0
parameters = @set parameters.ktilt = 1.0
parameters = @set parameters.kbend = 0.0

# Initialization
N = 2
x = [0.0,0.0]
y = [-1.05*parameters.r, 1.05*parameters.r]
z = [0.0,0.0]
px = [0.0, 0.0]
py = [-0.5, 0.5]
pz = [1.0, 1.0]
px = px ./ sqrt.(px.^2 + py.^2 + pz.^2)
py = py ./ sqrt.(px.^2 + py.^2 + pz.^2)
pz = pz ./ sqrt.(px.^2 + py.^2 + pz.^2)

# Integrator
integrator_alg = EM()

# Print
NSteps = 2000
NPrint = 10
NPlot = 10 # for style=:snapshots

# Image
make_gif = true
video_name = "video.gif"
azimuth = 0.0
elevation = 0.0
imgSize = (800, 800)
gifDuration = 10.0 # Total GIF duration in seconds
plane_z = nothing
plane_size = nothing
verbose=true

# Plot test
mkpath(string("results/", folder, "/"))
mkpath(string("results/", folder, "/test/"))
plot_test(parameters, string("results/", folder, "/test/"))

# Results directories
evolve(
    folder, 
    (parameters,),
    (x=x, y=y, z=z, px=px, py=py, pz=pz),
    NSteps; 
    gifDuration=gifDuration, 
    imgSize=imgSize, 
    azimuth=azimuth, 
    elevation=elevation, 
    color=color, 
    plane_z=plane_z, 
    plane_size=plane_size,
    make_gif=make_gif, 
    video_name=video_name,
    integrator_alg=integrator_alg,
    verbose=verbose,
    NPrint=NPrint,
    NPlot=NPlot
)