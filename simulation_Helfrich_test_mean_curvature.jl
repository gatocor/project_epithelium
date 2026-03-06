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
using Statistics
backend = CUDA.has_cuda() ? CUDA.CUDABackend() : CPU()

# using GLMakie; color = (:lightblue, 1.00)

Random.seed!(0)

# Check if GLMakie is being used for interactive display

using ProjectEpithelium
using ProjectEpithelium.Helfrich: parametersBase, agent, plot_test

parameters = deepcopy(parametersBase)

folder = replace(splitext(basename(@__FILE__))[1], "simulation_" => "")

include("cellDistributions.jl")
include("auxiliarPlot.jl")
include("auxiliarEvolve.jl")

# Overwritte default parameters ################################################################################################################################################

# Initialization
density = 0.8
radius_min = 1
radius_max = 50

# Storage for results
radii_sphere = Float64[]
H_means_sphere = Float64[]
H_stds_sphere = Float64[]

radii_cylinder = Float64[]
H_means_cylinder = Float64[]
H_stds_cylinder = Float64[]

K_means_sphere = Float64[]
K_stds_sphere = Float64[]

K_means_cylinder = Float64[]
K_stds_cylinder = Float64[]

# ============ SPHERE TEST ============
println("\n=== SPHERE TEST ===")
for radius in radius_min:radius_max

surfaceArea = 4 * π * radius^2
N = Int(round(density * surfaceArea))
println("Radius: ", radius, " - N: ", N)
N, x, y, z = randSphereSurface3D(N, radius; center=(0.,0.,0.), noise=(-0.01,0.01), diameter=2.0*parameters.r, seed=0)
px = x./ radius
py = y./ radius
pz = z./ radius

# Integrator
integrator_alg = EM()

# Print
NSteps = 0
NPrint = 10
NPlot = 10 # for style=:snapshots

# Image
make_gif = false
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
obj = evolve(
    folder, 
    (parameters,),
    (x=x, y=y, z=z, px=px, py=py, pz=pz),
    NSteps; 
    gifDuration=gifDuration, 
    imgSize=imgSize, 
    azimuth=azimuth, 
    elevation=elevation, 
    color=:lightblue, 
    plane_z=plane_z, 
    plane_size=plane_size,
    make_gif=make_gif, 
    video_name=video_name,
    integrator_alg=integrator_alg,
    verbose=verbose,
    NPrint=NPrint,
    NPlot=NPlot
)

# Save H values for this radius
H_values = Array(obj.n.H)
K_values = Array(obj.n.K)
push!(radii_sphere, radius)
push!(H_means_sphere, mean(H_values))
push!(H_stds_sphere, std(H_values))
push!(K_means_sphere, mean(K_values))
push!(K_stds_sphere, std(K_values))
println("Sphere Radius: $radius, Mean H: $(mean(H_values)), Expected H: $(1/radius), Mean K: $(mean(K_values)), Expected K: $(1/radius^2)")

end

# ============ CYLINDER TEST ============
println("\n=== CYLINDER TEST ===")
cylinder_height = 20.0  # Fixed height for cylinder

for radius in radius_min:radius_max

surfaceArea = 2 * π * radius * cylinder_height  # Lateral surface only
N = Int(round(density * surfaceArea))
println("Cylinder Radius: ", radius, " - N: ", N)
N, x, y, z = randCylinderSurface3D(N, radius, cylinder_height; center=(0.,0.,0.), noise=(-0.01,0.01), diameter=2.0*parameters.r, seed=0)

# Polarity: radial outward (perpendicular to cylinder axis)
r_xy = sqrt.(x.^2 .+ y.^2)
px = x ./ r_xy
py = y ./ r_xy
pz = zeros(length(x))

# Integrator
integrator_alg = EM()

# Print
NSteps = 0
NPrint = 10
NPlot = 10

# Image
make_gif = false
video_name = "video.gif"
azimuth = 0.0
elevation = 0.0
imgSize = (800, 800)
gifDuration = 10.0
plane_z = nothing
plane_size = nothing
verbose = true

# Results directories
obj = evolve(
    folder, 
    (parameters,),
    (x=x, y=y, z=z, px=px, py=py, pz=pz),
    NSteps; 
    gifDuration=gifDuration, 
    imgSize=imgSize, 
    azimuth=azimuth, 
    elevation=elevation, 
    color=:lightblue, 
    plane_z=plane_z, 
    plane_size=plane_size,
    make_gif=make_gif, 
    video_name=video_name,
    integrator_alg=integrator_alg,
    verbose=verbose,
    NPrint=NPrint,
    NPlot=NPlot
)

# Save H values for this radius
H_values = Array(obj.n.H)
K_values = Array(obj.n.K)
push!(radii_cylinder, radius)
push!(H_means_cylinder, mean(H_values))
push!(H_stds_cylinder, std(H_values))
push!(K_means_cylinder, mean(K_values))
push!(K_stds_cylinder, std(K_values))
println("Cylinder Radius: $radius, Mean H: $(mean(H_values)), Expected H: $(1/(2*radius)), Mean K: $(mean(K_values)), Expected K: 0")

end

# Plot radius vs H
fig = Figure(size=(1000, 600))
ax = Axis(fig[1, 1], 
    xlabel="Radius", 
    ylabel="Mean Curvature H",
    title="Mean Curvature vs Radius: Sphere and Cylinder"
)

# Plot sphere measured H with error bars
errorbars!(ax, radii_sphere, H_means_sphere, H_stds_sphere, color=:blue)
scatter!(ax, radii_sphere, H_means_sphere, color=:blue, markersize=10, label="Sphere (measured)")

# Plot cylinder measured H with error bars
errorbars!(ax, radii_cylinder, H_means_cylinder, H_stds_cylinder, color=:green)
scatter!(ax, radii_cylinder, H_means_cylinder, color=:green, markersize=10, label="Cylinder (measured)")

# Plot theoretical curves
r_theory = range(radius_min, radius_max, length=100)
lines!(ax, r_theory, 1 ./ r_theory, color=:blue, linestyle=:dash, label="Sphere theory H = 1/R")
lines!(ax, r_theory, 1 ./ (2 .* r_theory), color=:green, linestyle=:dash, label="Cylinder theory H = 1/(2R)")

axislegend(ax, position=:rt)

save(string("results/", folder, "/radius_vs_H.png"), fig)
println("Plot saved to results/$folder/radius_vs_H.png")

# Plot radius vs K (Gaussian curvature)
fig2 = Figure(size=(1000, 600))
ax2 = Axis(fig2[1, 1], 
    xlabel="Radius", 
    ylabel="Gaussian Curvature K",
    title="Gaussian Curvature vs Radius: Sphere and Cylinder"
)

# Plot sphere measured K with error bars
errorbars!(ax2, radii_sphere, K_means_sphere, K_stds_sphere, color=:blue)
scatter!(ax2, radii_sphere, K_means_sphere, color=:blue, markersize=10, label="Sphere (measured)")

# Plot cylinder measured K with error bars
errorbars!(ax2, radii_cylinder, K_means_cylinder, K_stds_cylinder, color=:green)
scatter!(ax2, radii_cylinder, K_means_cylinder, color=:green, markersize=10, label="Cylinder (measured)")

# Plot theoretical curves
r_theory = range(radius_min, radius_max, length=100)
lines!(ax2, r_theory, 1 ./ (r_theory.^2), color=:blue, linestyle=:dash, label="Sphere theory K = 1/R²")
lines!(ax2, r_theory, zeros(length(r_theory)), color=:green, linestyle=:dash, label="Cylinder theory K = 0")

axislegend(ax2, position=:rt)

save(string("results/", folder, "/radius_vs_K.png"), fig2)
println("Plot saved to results/$folder/radius_vs_K.png")