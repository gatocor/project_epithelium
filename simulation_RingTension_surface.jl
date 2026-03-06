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

parameters = @set parameters.DG = 1.0 * sqrt(2 * parameters.kbT)
parameters = @set parameters.Dr = 0.0 * sqrt(2 * parameters.kbT)
parameters = @set parameters.ζG = 1.0 #* sqrt(2 * parameters.kbT * parameters.ζG)
parameters = @set parameters.ζr = 20.0 #* sqrt(2 * parameters.kbT * parameters.ζr)
parameters = @set parameters.ktilt = 2.0
parameters = @set parameters.kbend = 0.0
parameters = @set parameters.ε = 40.0
parameters = @set parameters.dt = 0.00005

# Initialization
N, x, y, z = hexagonalDisk(5.0; cellRadius=parameters.r, center=(0.,0.,0.), zNoise=(-0.1,0.1), seed=0, zPush=0.1)
px = zeros(N)
py = zeros(N)
pz = ones(N)

# Integrator
integrator_alg = EM()

# Print
NSteps = 200000
NPrint = 500
NPlot = 500 # for style=:snapshots

# Image
make_gif = true
video_name = "video.gif"
azimuth = 0.0
elevation = 0.0#45.0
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
    plane_z=plane_z, 
    plane_size=plane_size,
    make_gif=make_gif, 
    video_name=video_name,
    integrator_alg=integrator_alg,
    verbose=verbose,
    NPrint=NPrint,
    NPlot=NPlot,
    color=:ρ, cmin=5.5, cmax=7.0, colormap=:viridis, alpha=1.0
)