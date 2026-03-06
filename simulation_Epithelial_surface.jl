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
using ProjectEpithelium.Epithelial: parametersBase, agent, plot_test

parameters = deepcopy(parametersBase)

folder = replace(splitext(basename(@__FILE__))[1], "simulation_" => "")

include("cellDistributions.jl")
include("auxiliarPlot.jl")
include("auxiliarEvolve.jl")

# Overwritte default parameters ################################################################################################################################################
parameters = @set parameters.D = 1.0
parameters = @set parameters.Dp = 1.0
parameters = @set parameters.γ = 1.0
parameters = @set parameters.γp = 1.0
parameters = @set parameters.κAttr = 0.0
parameters = @set parameters.κAdh = 0.0
parameters = @set parameters.κBending = 0.0
parameters = @set parameters.κGaussian = 0.0
parameters = @set parameters.κConf = 0.0
parameters = @set parameters.g = 0.1
parameters = @set parameters.dt = 0.0001

# Initialization
N = 20
N, x, y, z = randZPlane3D(N, parameters.Lx, parameters.Ly; center=(0.,0.,0.), noise=0.0, seed=0, diameter=parameters.r)
px = zeros(N)
py = zeros(N)
pz = ones(N)

# Integrator
integrator_alg = EM()

# Print
NSteps = 2000
NPrint = 500
NPlot = 500 # for style=:snapshots

# Image
make_gif = true
video_name = "video.gif"
azimuth = 0.0 * π / 180
elevation = 90.0 * π / 180
imgSize = (800, 800)
gifDuration = 10.0 # Total GIF duration in seconds
plane_z = parameters.zPlane
plane_size = parameters.Lx/2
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