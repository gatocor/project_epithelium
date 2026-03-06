module Epithelial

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
    N_neighbors = 6,                  #Cutoff for neighbors
    r_neighbors = 0.0,                #DERIVED cutoff for neighbors, will be set later based on σ

    # Curvature parameters    
        # Weighting
    σ_k_ratio = 0.2,                  #Ratio between σ and k for exponential decay
    γw = 0.2,                         #DERIVED parameter for curvature weighting
    w0 = 1.0,                         #Weight for curvature in polarity
        # Repulsion parameters plane
    n = 2,                            #Cutoff exponent
    κBending = 1.0,                   #Bending rigidity
    κGaussian = 0.0,                  #Gaussian rigidity
    C_0 = 0.0,                        #Spontaneous curvature

    # Repulsion parameters plane
    zPlane = 0.0,                     #Position of the plane for repulsion
    zPlaneEffective = 0.0,            #Derived position of the plane for repulsion, will be set later based on σ

    # Attraction parameters
    nAttr = 4,                            #Cutoff exponent
    κAttr = 40.0,                         #Rep and Att strength
    ρStar = 6.0,                      #Preferred density for attraction
    nHill = 4,                        #Hill exponent for alignment

    # Adhesion parameters
    κAdh = 1.0,                       #Adhesion strength
    σ2Adh = 0.1,                      #Adhesion range

    # Confinement
    g = 1.0,                          #Gravity strength
    κConf = 1.0,                      #Confinement strength

    # Noise
    D = 1.0,                         #Translational noise strength
    Dp = 1.0,                        #Rotational noise strength

    # Friction
    γ = 1.0,                          #Friction coefficient for translation
    γp = 1.0,                         #Friction coefficient for polarity

    # Derived
    k = 0.7,                          
    rcut = 0.0,
    ratt = 0.0,
    A = 0.0,
    C = 0.0,
    rcc = 0.0,
    rga = 0.0,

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
# Derived parameter for plotting (must come before zPlane)
parametersBase = @set parametersBase.r = 0.5*parametersBase.σ 
parametersBase = @set parametersBase.zPlane = -parametersBase.r
parametersBase = @set parametersBase.zPlaneEffective = parametersBase.zPlane - parametersBase.r
parametersBase = @set parametersBase.rcut = 2.1*parametersBase.σ
parametersBase = @set parametersBase.ratt = 1.4*parametersBase.σ
parametersBase = @set parametersBase.A = log(2)*((parametersBase.rcut/parametersBase.ratt)^parametersBase.n - 1)
parametersBase = @set parametersBase.C = 0.25*log(1+exp(4*parametersBase.ρStar))
parametersBase = @set parametersBase.rcc = 3.0*parametersBase.σ
parametersBase = @set parametersBase.rga = 1.5*parametersBase.σ
parametersBase = @set parametersBase.k = parametersBase.σ * parametersBase.σ_k_ratio

dt = parametersBase.dt#*parametersBase.σ/parametersBase.D

################################################################################################################################################

macro f_cut(r, A, rcut, n)
    quote
        if $(esc(r)) < $(esc(rcut))
            exp( $(esc(A)) * ( 1 + 1 / ( ($(esc(r))/$(esc(rcut)))^$(esc(n)) - 1 ) ) )
        else
            0.0
        end
    end
end

macro hill(d, k, n)
    quote
        $(esc(d))^$(esc(n)) / ( $(esc(d))^$(esc(n)) + $(esc(k))^$(esc(n)) )
    end
end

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

macro U_rep(r, σ, rcut)
    quote
        if $(esc(r)) < $(esc(rcut))
            exp(-20*( $(esc(r))/$(esc(σ)) - 1 ))
        else
            0.0
        end
    end
end

macro U_adhesion(r, κAdh, σ2Adh)
    quote
        -$(esc(κAdh)) * exp(- ( ($(esc(r))-1)^2 / $(esc(σ2Adh))^2 ) )
    end
end

macro U_confinment(z, zPlane, κConf, g)
    quote
        $(esc(κConf)) * ($(esc(z)) - $(esc(zPlane)))^2 + $(esc(g)) * $(esc(z))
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
        ρ = Float64,
    )
)

@addSDE model=agent function mechanics(du,u,p,t)    

    p = p[1]

    # Reset accumulative parameters
    @. u.n.H = 0.0
    @. u.n.wNorm = 0.0
    @. u.n.ρ = 0.0
    @. du.n.x = 0.0
    @. du.n.y = 0.0
    @. du.n.z = 0.0
    @. du.n.px = 0.0
    @. du.n.py = 0.0
    @. du.n.pz = 0.0
    
    # Weight pass
    @kernel_launch ndrange=length(u.n.x) function density_pass(du,u,p,t)

        i = @index(Global)
        x = u.n.x; y = u.n.y; z = u.n.z
        px = u.n.px; py = u.n.py; pz = u.n.pz
        x_i = x[i]; y_i = y[i]; z_i = z[i]
        px_i = px[i]; py_i = py[i]; pz_i = pz[i]

        for j in iterateOverNeighbors(u.n, x_i, y_i, z_i)
            if i >= j
                continue
            end

            x_j = x[j]; y_j = y[j]; z_j = z[j]
            px_j = px[j]; py_j = py[j]; pz_j = pz[j]
            rhatx, rhaty, rhatz = @normalize(x_i - x_j, y_i - y_j, z_i - z_j)
            r = @norm(x_i-x_j, y_i-y_j, z_i-z_j)

            # Weight curvature
            weight = @expDecay(r, p.w0, p.γw)

            @atomic u.n.wNorm[i] += weight
            @atomic u.n.wNorm[j] += weight

            # Density
            cx_i, cy_i, cz_i = @cross(px_i, py_i, pz_i, rhatx, rhaty, rhatz)
            cx_j, cy_j, cz_j = @cross(px_j, py_j, pz_j, rhatx, rhaty, rhatz)
            d = abs(@dot(cx_i, cy_i, cz_i, cx_j, cy_j, cz_j))
            h_ = @f_cut(r, p.A, p.rcut, p.n) * @hill(d, p.k, p.nHill)

            @atomic u.n.ρ[i] += h_
            @atomic u.n.ρ[j] += h_

        end
    end

    # Forces pass
    @kernel_launch ndrange=length(u.n.x) function forces_pass(du,u,p,t)

        i = @index(Global)
        x = u.n.x; y = u.n.y; z = u.n.z
        px = u.n.px; py = u.n.py; pz = u.n.pz
        wNorm = u.n.wNorm

        x_i = x[i]; y_i = y[i]; z_i = z[i]
        px_i = px[i]; py_i = py[i]; pz_i = pz[i]
        ρ_i = u.n.ρ[i]
        wNorm_i = wNorm[i]
        
        #Potentials only for individuals
        @diffsym begin
            z = sqrt((z_i - p.zPlaneEffective)^2)
            # Repulsion from plane
            URepPlane = @U_rep(z, p.σ, p.r_neighbors)
            # Adhesion to plane
            UAdhPlane = @U_adhesion(z, p.κAdh, p.σ2Adh)
            # Confinement
            UConfPlane = @U_confinment(z_i, p.zPlane, p.κConf, p.g)
            # Total
            U = URepPlane + UAdhPlane + UConfPlane
        end derivatives=(
            dU_dxi = (U, x_i), dU_dyi = (U, y_i), dU_dzi = (U, z_i),
            dU_dpxi = (U, px_i), dU_dpyi = (U, py_i), dU_dpzi = (U, pz_i),
        )

        du.n.x[i] -= dU_dxi / p.γ
        du.n.y[i] -= dU_dyi / p.γ
        du.n.z[i] -= dU_dzi / p.γ
        du.n.px[i] -= dU_dpxi / p.γp
        du.n.py[i] -= dU_dpyi / p.γp
        du.n.pz[i] -= dU_dpzi / p.γp

        #Potentials with neighbors
        for j in iterateOverNeighbors(u.n, x_i, y_i, z_i)
            if i >= j
                continue
            end

            x_j = x[j]; y_j = y[j]; z_j = z[j]
            px_j = px[j]; py_j = py[j]; pz_j = pz[j]
            ρ_j = u.n.ρ[j]
            wNorm_j = wNorm[j]

            #Periodic positioning
            x_j = posRelPeriodicBoundary(x_j, x_i, -p.Lx/2, p.Lx/2)
            y_j = posRelPeriodicBoundary(y_j, y_i, -p.Ly/2, p.Ly/2)
            z_j = posRelPeriodicBoundary(z_j, z_i, -p.Lz/2, p.Lz/2)

            @diffsym begin
                #Auxiliar
                r = @norm(x_i-x_j, y_i-y_j, z_i-z_j)
                rhatx, rhaty, rhatz = @normalize(x_i - x_j, y_i - y_j, z_i - z_j)
                px_ij = (px_i-px_j)
                py_ij = (py_i-py_j)
                pz_ij = (pz_i-pz_j)
                #Repulsion
                URep = @U_rep(r, p.σ, p.rcut)
                # Repulsion from plane
                URepPlane = @U_rep_plane(z_i, p.σ, -p.r)
                # Gravity
                UGravity = @U_gravity(z_i, p.g)
                # Total
                U = URep + URepPlane + UGravity
            end derivatives=(
                dU_dxi = (U, x_i), dU_dyi = (U, y_i), dU_dzi = (U, z_i),
                dU_dxj = (U, x_j), dU_dyj = (U, y_j), dU_dzj = (U, z_j),
                dU_dpxi = (U, px_i), dU_dpyi = (U, py_i), dU_dpzi = (U, pz_i),
                dU_dpxj = (U, px_j), dU_dpyj = (U, py_j), dU_dpzj = (U, pz_j),
            )

            pr = @dot(px_ij, py_ij, pz_ij, rx, ry, rz) / r

            weight = @expDecay(r, p.A, p.k)

            @atomic u.n.H[i] += pr * weight / wNorm_i
            @atomic u.n.H[j] += pr * weight / wNorm[j]

            @atomic u.n.K[i] += pr^2 * weight / wNorm_i
            @atomic u.n.K[j] += pr^2 * weight / wNorm[j]

        end

    end

end function noise!(du,u,p,t)

    p = p[1]

    @kernel_launch ndrange=length(u.n.x) function forces_noise(du,u,p,t)

        i = @index(Global)

        du.n.x[i] = p.D
        du.n.y[i] = p.D
        du.n.z[i] = p.D
        du.n.px[i] = p.Dp
        du.n.py[i] = p.Dp
        du.n.pz[i] = p.Dp

    end

end

@addRule model=agent function updatePositionsPolarities!(uNew, u, p, t)

    @kernel_launch ndrange=length(u.n.x) function update(uNew, u, p, t)

        p = p[1]

        i = @index(Global)

        # Normalize polarity
        px, py, pz = @normalize(u.n.px[i], u.n.py[i], u.n.pz[i])
        uNew.n.px[i] = px
        uNew.n.py[i] = py
        uNew.n.pz[i] = pz

        # Periodic positioning
        uNew.n.x[i] = posPeriodicBoundary(u.n.x[i], -p.Lx/2, p.Lx/2)
        uNew.n.y[i] = posPeriodicBoundary(u.n.y[i], -p.Ly/2, p.Ly/2)
        uNew.n.z[i] = posPeriodicBoundary(u.n.z[i], -p.Lz/2, p.Lz/2)
    end

end

#Test plots#############################################################################################################

function plot_test(parameters, savefolder)

end

end