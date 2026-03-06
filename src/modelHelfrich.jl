module Helfrich

export parametersBase, agent, plot_test

using CellBasedModels
using Accessors
using KernelAbstractions
using DifferentialEquations
using Atomix: @atomic
using GLMakie
GLMakie.activate!(; visible=false)
using Random

#############################################################################################################################################################

parametersBase = (
    σ = 1.0,                          #Rep diameter

    n = 2,                            #Cutoff exponent
    A = 1.0,                          #Amplitude for exponential decay
    N_neighbors = 6,
    σ_k_ratio = 0.2,                    #Ratio between σ and k for exponential decay

    # Derived
    r_neighbors = 0.0,
    k = 0.7,                          

    # Boundary
    NBoundary = 40,
    Lx = 0.0,
    Ly = 0.0,
    Lz = 0.0,

    # Derived for plotting
    r = 0.0,

    # Integration
    dt = 0.0001,
)

# Derived parameters for boundary
parametersBase = @set parametersBase.Lx = parametersBase.NBoundary*parametersBase.σ 
parametersBase = @set parametersBase.Ly = parametersBase.NBoundary*parametersBase.σ
parametersBase = @set parametersBase.Lz = parametersBase.NBoundary*parametersBase.σ
parametersBase = @set parametersBase.r_neighbors = parametersBase.N_neighbors * parametersBase.σ
# Derived parameter for plotting
parametersBase = @set parametersBase.r = 0.5*parametersBase.σ 
parametersBase = @set parametersBase.k = parametersBase.σ * parametersBase.σ_k_ratio

dt = parametersBase.dt#*parametersBase.σ/parametersBase.D

################################################################################################################################################

macro hillInv(d, k, n)
    quote
        1 / ( 1 + ($(esc(d))/$(esc(k)))^$(esc(n)) )
    end
end

macro expDecay(d, A, k)
    quote
        $(esc(A)) * exp(-$(esc(d)) / $(esc(k)))
    end
end

#############################################################################################################

# Define Agent and Rules
agent = AgentPoint(
    3, # number of spatial dimensions of the model

    # parameters of the agent (including id, x, y, z, already defined by default)
    (
        px = Float64,
        py = Float64,
        pz = Float64,
        H = Float64,
        K = Float64,
        wNorm = Float64,
    )
)

@addRule model=agent function mechanics(du,u,p,t)    

    p = p[1]

    # Reset accumulative parameters
    @. u.n.H = 0.0
    @. u.n.wNorm = 0.0
 
    # Weight pass
    @kernel_launch ndrange=length(u.n.x) function density_pass(du,u,p,t)

        i = @index(Global)
        x = u.n.x; y = u.n.y; z = u.n.z
        px = u.n.px; py = u.n.py; pz = u.n.pz
        x_i = x[i]; y_i = y[i]; z_i = z[i]

        for j in iterateOverNeighbors(u.n, x_i, y_i, z_i)
            if i >= j
                continue
            end

            x_j = x[j]; y_j = y[j]; z_j = z[j]

            r = @norm(x_i-x_j, y_i-y_j, z_i-z_j)
            weight = @expDecay(r, p.A, p.k)

            @atomic u.n.wNorm[i] += weight
            @atomic u.n.wNorm[j] += weight

        end
    end

    # Curvature pass
    @kernel_launch ndrange=length(u.n.x) function curvature_pass(du,u,p,t)

        i = @index(Global)
        x = u.n.x; y = u.n.y; z = u.n.z
        px = u.n.px; py = u.n.py; pz = u.n.pz
        wNorm = u.n.wNorm

        x_i = x[i]; y_i = y[i]; z_i = z[i]
        px_i = px[i]; py_i = py[i]; pz_i = pz[i]
        wNorm_i = wNorm[i]
        
        for j in iterateOverNeighbors(u.n, x_i, y_i, z_i)
            if i >= j
                continue
            end

            x_j = x[j]; y_j = y[j]; z_j = z[j]
            rx = x_i - x_j
            ry = y_i - y_j
            rz = z_i - z_j

            r = @norm(rx, ry, rz)

            px_ij = (px_i-px[j])
            py_ij = (py_i-py[j])
            pz_ij = (pz_i-pz[j])

            pr = @dot(px_ij, py_ij, pz_ij, rx, ry, rz) / r

            weight = @expDecay(r, p.A, p.k)

            @atomic u.n.H[i] += pr * weight / wNorm_i
            @atomic u.n.H[j] += pr * weight / wNorm[j]

            @atomic u.n.K[i] += pr^2 * weight / wNorm_i
            @atomic u.n.K[j] += pr^2 * weight / wNorm[j]

        end

    end

    @. u.n.K = 3 * u.n.H^2 - 2 * u.n.K 

end

#Test plots#############################################################################################################

function plot_test(parameters, savefolder)

end

end