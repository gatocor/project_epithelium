module RingTension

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
    ζG = 1.0,                         #Translational friction
    ζr = 1.0,                         #Rotational friction
    kbT = 1.0,                        #Thermal energy

    n = 4,                            #Cutoff exponent
    ε = 40.0,                         #Rep and Att strength
    ρStar = 6.0,
    ktilt = 20.0,
    kbend = 0.0,
    Cbd = 0.0,
    wcv_n = 12,

    DG = 0.01,
    Dr = 0.01,
    A = 0.,

    nHill = 50,                         #Hill exponent
    pHill = 0.99,
    k = 1.0,                          #Hill constant

    # Derived parameters
    C = 0,
    rcut = 0.0,
    ratt = 0.0,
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

#Derived parameters
parametersBase = @set parametersBase.rcut = 2.1*parametersBase.σ
parametersBase = @set parametersBase.ratt = 1.4*parametersBase.σ
parametersBase = @set parametersBase.A = log(2)*((parametersBase.rcut/parametersBase.ratt)^parametersBase.n - 1)
parametersBase = @set parametersBase.C = 0.25*log(1+exp(4*parametersBase.ρStar))
parametersBase = @set parametersBase.rcc = 3.0*parametersBase.σ
parametersBase = @set parametersBase.rga = 1.5*parametersBase.σ
parametersBase = @set parametersBase.k = (1/parametersBase.pHill - 1)^(1/parametersBase.nHill)
# Derived parameters for boundary
parametersBase = @set parametersBase.Lx = parametersBase.NBoundary*parametersBase.σ 
parametersBase = @set parametersBase.Ly = parametersBase.NBoundary*parametersBase.σ
parametersBase = @set parametersBase.Lz = parametersBase.NBoundary*parametersBase.σ
# Derived parameter for plotting
parametersBase = @set parametersBase.r = 0.5*parametersBase.σ 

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

macro wcv(r, rga, rcc, n)
    quote
        if $(esc(r)) < $(esc(rcc))
            exp( ($(esc(r))/$(esc(rga)))^2 / ( ($(esc(r))/$(esc(rcc)))^$(esc(n)) - 1 ) )
        else
            0.0
        end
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

macro U_att(ρi, ρStar, C)
    quote
        0.25*log(1+exp(-4*($(esc(ρi)) - $(esc(ρStar))))) - $(esc(C))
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

#############################################################################################################

# Define Agent and Rules
agent = AgentPoint(
    3, # number of spatial dimensions of the model

    # parameters of the agent (including id, x, y, z, already defined by default)
    (
        px = Float64,
        py = Float64,
        pz = Float64,
        ρ = Float64,
    )
)

@addSDE model=agent function mechanics(du,u,p,t)    

    p = p[1]

    # Reset accumulative parameters
    @. u.n.ρ = 0.0
    @. du.n.x = 0.0
    @. du.n.y = 0.0
    @. du.n.z = 0.0
    @. du.n.px = 0.0
    @. du.n.py = 0.0
    @. du.n.pz = 0.0
    
    # Density pass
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

            r = @norm(x_i-x_j, y_i-y_j, z_i-z_j)
            rhatx, rhaty, rhatz = @normalize(x_i - x_j, y_i - y_j, z_i - z_j)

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
        x_i = x[i]; y_i = y[i]; z_i = z[i]
        px_i = px[i]; py_i = py[i]; pz_i = pz[i]

        for j in iterateOverNeighbors(u.n, x_i, y_i, z_i)
            if i >= j
                continue
            end

            x_j = x[j]; y_j = y[j]; z_j = z[j] 
            px_j = px[j]; py_j = py[j]; pz_j = pz[j]
            ρ_i = u.n.ρ[i]
            ρ_j = u.n.ρ[j]

            #Periodic positioning
            x_j = posRelPeriodicBoundary(x_j, x_i, -p.Lx/2, p.Lx/2)
            y_j = posRelPeriodicBoundary(y_j, y_i, -p.Ly/2, p.Ly/2)
            z_j = posRelPeriodicBoundary(z_j, z_i, -p.Lz/2, p.Lz/2)
            r_ext = @norm(x_i-x_j, y_i-y_j, z_i-z_j)
            # rhatx_ext, rhaty_ext, rhatz_ext = @normalize(x_i - x_j, y_i - y_j, z_i - z_j)

            @diffsym begin
                #Auxiliar
                r = @norm(x_i-x_j, y_i-y_j, z_i-z_j)
                rhatx, rhaty, rhatz = @normalize(x_i - x_j, y_i - y_j, z_i - z_j)
                #Repulsion
                URep = @U_rep(r, p.σ, p.rcut)
                # Tilt
                UTilt = ( @dot(px_i, py_i, pz_i, rhatx, rhaty, rhatz)^2 + @dot(px_j, py_j, pz_j, rhatx, rhaty, rhatz)^2 ) * @wcv(r, p.rga, p.rcc, p.wcv_n)
                # Bend
                UBend = @normSquared(px_i - px_j - p.Cbd*rhatx, py_i - py_j - p.Cbd*rhaty, pz_i - pz_j - p.Cbd*rhatz) * @wcv(r, p.rga, p.rcc, p.wcv_n)
                # Total
                U = URep + p.ktilt/2*UTilt + p.kbend/2*UBend
            end derivatives=(
                dU_dxi = (U, x_i), dU_dyi = (U, y_i), dU_dzi = (U, z_i),
                dU_dxj = (U, x_j), dU_dyj = (U, y_j), dU_dzj = (U, z_j),
                dU_dpxi = (U, px_i), dU_dpyi = (U, py_i), dU_dpzi = (U, pz_i),
                dU_dpxj = (U, px_j), dU_dpyj = (U, py_j), dU_dpzj = (U, pz_j),
            )

            @diffsym begin
                # Auxiliar
                r = @norm(x_i-x_j, y_i-y_j, z_i-z_j)
                rhatx, rhaty, rhatz = @normalize(x_i - x_j, y_i - y_j, z_i - z_j)
                # Attraction for particle i
                UAtt_i = @U_att(ρ_i, p.ρStar, p.C)
                # Attraction for particle j
                UAtt_j = @U_att(ρ_j, p.ρStar, p.C)
                
                cx_i, cy_i, cz_i = @cross(px_i, py_i, pz_i, rhatx, rhaty, rhatz)
                cx_j, cy_j, cz_j = @cross(px_j, py_j, pz_j, rhatx, rhaty, rhatz)
                d = abs(@dot(cx_i, cy_i, cz_i, cx_j, cy_j, cz_j))
                ρij = @f_cut(r, p.A, p.rcut, p.n) * @hill(d, p.k, p.nHill)
            end derivatives=(
                dUAtt_i_dρi = (UAtt_i, ρ_i),
                dUAtt_j_dρj = (UAtt_j, ρ_j),
                dρij_dxi = (ρij, x_i), dρij_dyi = (ρij, y_i), dρij_dzi = (ρij, z_i),
                dρij_dxj = (ρij, x_j), dρij_dyj = (ρij, y_j), dρij_dzj = (ρij, z_j),
                dρij_dpxi = (ρij, px_i), dρij_dpyi = (ρij, py_i), dρij_dpzi = (ρij, pz_i),
                dρij_dpxj = (ρij, px_j), dρij_dpyj = (ρij, py_j), dρij_dpzj = (ρij, pz_j),
            )
            # Combine contributions from both U_att(ρ_i) and U_att(ρ_j)
            dUAtt_tot = dUAtt_i_dρi + dUAtt_j_dρj
            dUAtt_dxi = dUAtt_tot * dρij_dxi; dUAtt_dyi = dUAtt_tot * dρij_dyi; dUAtt_dzi = dUAtt_tot * dρij_dzi
            dUAtt_dxj = dUAtt_tot * dρij_dxj; dUAtt_dyj = dUAtt_tot * dρij_dyj; dUAtt_dzj = dUAtt_tot * dρij_dzj
            dUAtt_dpxi = dUAtt_tot * dρij_dpxi; dUAtt_dpyi = dUAtt_tot * dρij_dpyi; dUAtt_dpzi = dUAtt_tot * dρij_dpzi
            dUAtt_dpxj = dUAtt_tot * dρij_dpxj; dUAtt_dpyj = dUAtt_tot * dρij_dpyj; dUAtt_dpzj = dUAtt_tot * dρij_dpzj

            # Update forces
            @atomic du.n.x[i] -= p.ζG * ( dU_dxi + p.ε*dUAtt_dxi )
            @atomic du.n.y[i] -= p.ζG * ( dU_dyi + p.ε*dUAtt_dyi )
            @atomic du.n.z[i] -= p.ζG * ( dU_dzi + p.ε*dUAtt_dzi )
            @atomic du.n.px[i] -= p.ζr * ( dU_dpxi + p.ε*dUAtt_dpxi )
            @atomic du.n.py[i] -= p.ζr * ( dU_dpyi + p.ε*dUAtt_dpyi )
            @atomic du.n.pz[i] -= p.ζr * ( dU_dpzi + p.ε*dUAtt_dpzi )

            @atomic du.n.x[j] -= p.ζG * ( dU_dxj + p.ε*dUAtt_dxj )
            @atomic du.n.y[j] -= p.ζG * ( dU_dyj + p.ε*dUAtt_dyj )
            @atomic du.n.z[j] -= p.ζG * ( dU_dzj + p.ε*dUAtt_dzj )
            @atomic du.n.px[j] -= p.ζr * ( dU_dpxj + p.ε*dUAtt_dpxj )
            @atomic du.n.py[j] -= p.ζr * ( dU_dpyj + p.ε*dUAtt_dpyj )
            @atomic du.n.pz[j] -= p.ζr * ( dU_dpzj + p.ε*dUAtt_dpzj )

        end
    
    end

end function noise!(du,u,p,t)

    p = p[1]

    @kernel_launch ndrange=length(u.n.x) function forces_noise(du,u,p,t)

        i = @index(Global)

        du.n.x[i] = p.DG
        du.n.y[i] = p.DG
        du.n.z[i] = p.DG
        du.n.px[i] = p.Dr
        du.n.py[i] = p.Dr
        du.n.pz[i] = p.Dr

    end

end

@addRule model=agent function updatePolarities!(uNew, u, p, t)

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

    fig = Figure(size=(1000, 600))

    # Plot U rep
    ax = Axis(fig[1, 1], title="U_rep", xlabel="r", ylabel="U_rep")

    σ = parameters.σ
    rcut = parameters.rcut
    r_vec = collect(0.1:0.01σ:3σ)

    u_vec = [@U_rep(r, σ, rcut) for r in r_vec]

    lines!(ax, r_vec, u_vec)
    ylims!(ax, 0., 1.)

    # Plot U att
    ax = Axis(fig[1, 2], title="U_att", xlabel="ρ", ylabel="U_att")

    ρStar = parameters.ρStar
    C = parameters.C
    ρ_vec = collect(0.0:0.1:30)

    u_vec = [@U_att(ρi, ρStar, C) for ρi in ρ_vec]

    lines!(ax, ρ_vec, u_vec)

    # Plot f_cut
    ax = Axis(fig[2, 1], title="f_cut", xlabel="r", ylabel="f_cut")

    A = parameters.A
    rcut = parameters.rcut
    n = parameters.n
    r_vec = collect(0.0:0.01σ:3σ)

    u_vec = [@f_cut(r, A, rcut, n) for r in r_vec]

    lines!(ax, r_vec, u_vec)

    # Plot wcv
    ax = Axis(fig[2, 2], title="wcv", xlabel="r", ylabel="wcv")

    rga = parameters.rga
    rcc = parameters.rcc
    n = parameters.wcv_n
    r_vec = collect(0.0:0.01σ:3σ)

    u_vec = [@wcv(r, rga, rcc, n) for r in r_vec]

    lines!(ax, r_vec, u_vec)

    # Display all parameters in a column
    param_str = join(["$k = $(round(v, digits=4))" for (k, v) in pairs(parameters)], "\n")
    Label(fig[1:2, 3], param_str, fontsize=12, halign=:left, valign=:top)
    colsize!(fig.layout, 3, Auto(0.4))

    save(joinpath(savefolder, "potentials.png"), fig)

end

end

