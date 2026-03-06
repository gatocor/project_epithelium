module Noguchi2011Bilayer

export parametersBase, agent, plot_test

using CellBasedModels
using Accessors
using KernelAbstractions
using DifferentialEquations
using Atomix: @atomic
using CairoMakie
using Random

#############################################################################################################################################################

parametersBase = (
    σ = 1.0,                          #Rep diameter
    m = 1.0,
    I = 1.0,
    ζG = 1.0,                         #Translational friction
    ζr = 1.0,                         #Rotational friction
    kbT = 1.0,                        #Thermal energy

    n = 6,                            #Cutoff exponent
    ε = 2.0,                          #Rep and Att strength
    ρStar = 14.0,
    ktilt = 8.0,
    kbend = 0.0,
    Cbd = 0.0,
    DG = 0.01,
    Dr = 0.01,
    A = 0.,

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
parametersBase = @set parametersBase.rcut = 2.4*parametersBase.σ
parametersBase = @set parametersBase.ratt = 1.9*parametersBase.σ
parametersBase = @set parametersBase.A = log(2)*((parametersBase.rcut/parametersBase.ratt)^parametersBase.n - 1)
parametersBase = @set parametersBase.C = 0.25*log(1+exp(4*parametersBase.ρStar))
parametersBase = @set parametersBase.rcc = 3.0*parametersBase.σ
parametersBase = @set parametersBase.rga = 1.5*parametersBase.σ
# Derived parameters for boundary
parametersBase = @set parametersBase.Lx = parametersBase.NBoundary*parametersBase.σ 
parametersBase = @set parametersBase.Ly = parametersBase.NBoundary*parametersBase.σ
parametersBase = @set parametersBase.Lz = parametersBase.NBoundary*parametersBase.σ
# Derived parameter for plotting
parametersBase = @set parametersBase.r = 0.5*parametersBase.σ 

dt = parametersBase.dt#*parametersBase.σ/parametersBase.D

# Overwritte default parameters ################################################################################################################################################

parametersBase = @set parametersBase.DG = 0.1 * sqrt(2 * parametersBase.kbT * parametersBase.ζG)
parametersBase = @set parametersBase.Dr = 0.1 * sqrt(2 * parametersBase.kbT * parametersBase.ζr)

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

#############################################################################################################

# Define Agent and Rules
agent = AgentPoint(
    3, # number of spatial dimensions of the model

    # parameters of the agent (including id, x, y, z, already defined by default)
    (
        vx = Float64,
        vy = Float64,
        vz = Float64,
        px = Float64,
        py = Float64,
        pz = Float64,
        wx = Float64,
        wy = Float64,
        wz = Float64,
        ρ = Float64,
    )
)

@addSDE model=agent function mechanics(du,u,p,t)    

    custom_integrator = p[2]
    p = p[1]

    # Reset accumulative parameters
    @. u.n.ρ = 0.0
    @. du.n.vx = 0.0
    @. du.n.vy = 0.0
    @. du.n.vz = 0.0
    @. du.n.wx = 0.0
    @. du.n.wy = 0.0
    @. du.n.wz = 0.0
    
    # Density pass
    @kernel_launch ndrange=length(u.n.x) function density_pass(du,u,p,t)

        i = @index(Global)
        x = u.n.x; y = u.n.y; z = u.n.z
        x_i = x[i]; y_i = y[i]; z_i = z[i]

        for j in iterateOverNeighbors(u.n, x_i, y_i, z_i)
            if i >= j
                continue
            end

            r = @norm(x_i-x[j], y_i-y[j], z_i-z[j])

            h_ = @f_cut(r, p.A, p.rcut, p.n)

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

            #Periodic positioning
            x_j = posRelPeriodicBoundary(x_j, x_i, -p.Lx/2, p.Lx/2)
            y_j = posRelPeriodicBoundary(y_j, y_i, -p.Ly/2, p.Ly/2)
            z_j = posRelPeriodicBoundary(z_j, z_i, -p.Lz/2, p.Lz/2)

            @diffsym begin
                #Auxiliar
                r = @norm(x_i-x_j, y_i-y_j, z_i-z_j)
                re = @norm(x_i+px_i - (x_j+px_j), y_i+py_i - (y_j+py_j), z_i+pz_i - (z_j+pz_j))
                rhatx, rhaty, rhatz = @normalize(x_i - x_j, y_i - y_j, z_i - z_j)
                #Repulsion
                URep = @U_rep(r, p.σ, p.rcut)
                # Tilt
                UTilt = ( @dot(px_i, py_i, pz_i, rhatx, rhaty, rhatz)^2 + @dot(px_j, py_j, pz_j, rhatx, rhaty, rhatz)^2 ) * @wcv(re, p.rga, p.rcc, p.n)
                # Bend
                UBend = @normSquared(px_i - px_j - p.Cbd*rhatx, py_i - py_j - p.Cbd*rhaty, pz_i - pz_j - p.Cbd*rhatz) * @wcv(re, p.rga, p.rcc, p.n)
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
                # Attraction
                UAtt = @U_att(ρ_i, p.ρStar, p.C)
                ρi = @f_cut(r, p.A, p.rcut, p.n)
            end derivatives=(
                dUAtt_dρi = (UAtt, ρ_i),
                dρi_dxi = (ρi, x_i), dρi_dyi = (ρi, y_i), dρi_dzi = (ρi, z_i),
                dρi_dxj = (ρi, x_j), dρi_dyj = (ρi, y_j), dρi_dzj = (ρi, z_j),
            )
            dUAtt_dxi = dUAtt_dρi * dρi_dxi; dUAtt_dyi = dUAtt_dρi * dρi_dyi; dUAtt_dzi = dUAtt_dρi * dρi_dzi;
            dUAtt_dxj = dUAtt_dρi * dρi_dxj; dUAtt_dyj = dUAtt_dρi * dρi_dyj; dUAtt_dzj = dUAtt_dρi * dρi_dzj

            # Update forces
            @atomic du.n.vx[i] -= dU_dxi + p.ε*dUAtt_dxi
            @atomic du.n.vy[i] -= dU_dyi + p.ε*dUAtt_dyi
            @atomic du.n.vz[i] -= dU_dzi + p.ε*dUAtt_dzi
            @atomic du.n.wx[i] -= dU_dpxi
            @atomic du.n.wy[i] -= dU_dpyi
            @atomic du.n.wz[i] -= dU_dpzi

            @atomic du.n.vx[j] -= dU_dxj + p.ε*dUAtt_dxj
            @atomic du.n.vy[j] -= dU_dyj + p.ε*dUAtt_dyj
            @atomic du.n.vz[j] -= dU_dzj + p.ε*dUAtt_dzj
            @atomic du.n.wx[j] -= dU_dpxj
            @atomic du.n.wy[j] -= dU_dpyj
            @atomic du.n.wz[j] -= dU_dpzj

        end
    
    end

    # Equations pass
    if !custom_integrator
        @kernel_launch ndrange=length(u.n.x) function equations_pass(du,u,p,t)

            i = @index(Global)
            x = u.n.x; y = u.n.y; z = u.n.z
            vx = u.n.vx; vy = u.n.vy; vz = u.n.vz
            wx = u.n.wx; wy = u.n.wy; wz = u.n.wz

            du.n.x[i] = vx[i]
            du.n.y[i] = vy[i]
            du.n.z[i] = vz[i]
            du.n.vx[i] -= p.ζG*vx[i] 
            du.n.vy[i] -= p.ζG*vy[i] 
            du.n.vz[i] -= p.ζG*vz[i] 

            wx_t, wy_t, wz_t = @tangent(du.n.wx[i], du.n.wy[i], du.n.wz[i], u.n.px[i], u.n.py[i], u.n.pz[i])
            # @print "wx_t: ", wx_t, " wy_t: ", wy_t, " wz_t: ", wz_t, "\n"

            du.n.px[i] = wx[i]
            du.n.py[i] = wy[i]
            du.n.pz[i] = wz[i]
            du.n.wx[i] = - p.ζr*wx[i] + wx_t
            du.n.wy[i] = - p.ζr*wy[i] + wy_t
            du.n.wz[i] = - p.ζr*wz[i] + wz_t

        end
        # println()
    end

end function noise!(du,u,p,t)

    custom_integrator = p[2]
    p = p[1]

    if !custom_integrator
        @kernel_launch ndrange=length(u.n.x) function forces_noise(du,u,p,t)

            i = @index(Global)

            du.n.vx[i] = p.DG
            du.n.vy[i] = p.DG
            du.n.vz[i] = p.DG
            du.n.wx[i] = p.Dr
            du.n.wy[i] = p.Dr
            du.n.wz[i] = p.Dr
            du.n.x[i] = 0.0
            du.n.y[i] = 0.0
            du.n.z[i] = 0.0
            du.n.px[i] = 0.0
            du.n.py[i] = 0.0
            du.n.pz[i] = 0.0

        end
    end

end

@addRule model=agent function updatePolarities!(uNew, u, p, t)

    @kernel_launch ndrange=length(u.n.x) function update(uNew, u, p, t)

        custom_integrator = p[2]
        p = p[1]

        i = @index(Global)

        # Normalize polarity
        if !custom_integrator
            px, py, pz = @normalize(u.n.px[i], u.n.py[i], u.n.pz[i])
            uNew.n.px[i] = px
            uNew.n.py[i] = py
            uNew.n.pz[i] = pz

            n = px * u.n.wx[i] + py * u.n.wy[i] + pz * u.n.wz[i]
            uNew.n.wx[i] = u.n.wx[i] - n * px
            uNew.n.wy[i] = u.n.wy[i] - n * py
            uNew.n.wz[i] = u.n.wz[i] - n * pz
        end

        # Periodic positioning
        uNew.n.x[i] = posPeriodicBoundary(u.n.x[i], -p.Lx/2, p.Lx/2)
        uNew.n.y[i] = posPeriodicBoundary(u.n.y[i], -p.Ly/2, p.Ly/2)
        uNew.n.z[i] = posPeriodicBoundary(u.n.z[i], -p.Lz/2, p.Lz/2)
    end

    # println("r: ", @norm(uNew.n.x[1]-uNew.n.x[2], uNew.n.y[1]-uNew.n.y[2], uNew.n.z[1]-uNew.n.z[2]))

end

#Integrator#############################################################################################################

mutable struct Noguchi2011Integrator <: CellBasedModels.CustomIntegrator

    f
    g

    u
    du

    aux
    parameters

    ζG::Real
    ζr::Real
    kbT::Real
    m::Real
    I::Real

    a0::Real
    a1::Real
    b0::Real
    b1::Real

    dt::Real
    t::Real

    function Noguchi2011Integrator(ζG, ζr, kbT, m, I)
        return new(
            nothing, nothing,
            nothing, nothing,
            nothing, nothing,
            ζG, ζr, kbT, m, I, 
            0.0, 0.0, 0.0, 0.0,
            0.0, 0.0, 
        )
    end

end

function DifferentialEquations.init(problem::SDEProblem, integrator::Noguchi2011Integrator; kwargs...)

    integrator.f = problem.f
    integrator.g = problem.g
    integrator.u = copy(problem.u0)
    integrator.du = similar(problem.u0)
    integrator.parameters = problem.p
    integrator.dt = kwargs[:dt]
    integrator.t = problem.tspan[1]
    integrator.a0 = (1.0-integrator.ζG*integrator.dt/(2*integrator.m)) / (1.0+integrator.ζG*integrator.dt/(2*integrator.m))
    integrator.a1 = integrator.dt/(integrator.m) / (1.0+integrator.ζG*integrator.dt/(2*integrator.m))
    integrator.b0 = (1.0-integrator.ζr*integrator.dt/(2*integrator.I)) / (1.0+integrator.ζr*integrator.dt/(2*integrator.I))
    integrator.b1 = integrator.dt/integrator.I / (1.0+integrator.ζr*integrator.dt/(2*integrator.I))

    integrator.aux = (
        rwx = similar(integrator.u.n.x), rwy = similar(integrator.u.n.x), rwz = similar(integrator.u.n.x),
        rvx = similar(integrator.u.n.x), rvy = similar(integrator.u.n.x), rvz = similar(integrator.u.n.x),
        λ = similar(integrator.u.n.x),
        ax = similar(integrator.u.n.x), ay = similar(integrator.u.n.x), az = similar(integrator.u.n.x),
        au = similar(integrator.u.n.x),
        px = similar(integrator.u.n.x), py = similar(integrator.u.n.x), pz = similar(integrator.u.n.x),
        wx = similar(integrator.u.n.x), wy = similar(integrator.u.n.x), wz = similar(integrator.u.n.x),
        wu = similar(integrator.u.n.x),
        p = similar(integrator.u.n.x),
    )

    initial_step!(integrator)

    return integrator

end

function initial_step!(integrator::Noguchi2011Integrator)

    aux = integrator.aux

    # Initial half step for positions
    integrator.u.n.x .= integrator.u.n.x .+ integrator.u.n.vx .* integrator.dt/2
    integrator.u.n.y .= integrator.u.n.y .+ integrator.u.n.vy .* integrator.dt/2
    integrator.u.n.z .= integrator.u.n.z .+ integrator.u.n.vz .* integrator.dt/2

    integrator.u.n.px .= integrator.u.n.px .+ integrator.u.n.wx .* integrator.dt/2
    integrator.u.n.py .= integrator.u.n.py .+ integrator.u.n.wy .* integrator.dt/2
    integrator.u.n.pz .= integrator.u.n.pz .+ integrator.u.n.wz .* integrator.dt/2
    aux.p .= sqrt.(integrator.u.n.px.^2 + integrator.u.n.py.^2 + integrator.u.n.pz.^2)
    integrator.u.n.px .= integrator.u.n.px ./ aux.p
    integrator.u.n.py .= integrator.u.n.py ./ aux.p
    integrator.u.n.pz .= integrator.u.n.pz ./ aux.p

end

function DifferentialEquations.step!(integrator::Noguchi2011Integrator, dt=integrator.dt, stop_at_tdt=true)

    aux = integrator.aux

    # Drift step
    integrator.f(integrator.du, integrator.u, integrator.parameters, integrator.t)

    # Initialize random noise
    rand!(aux.rwx)
    rand!(aux.rwy)
    rand!(aux.rwz)
    rand!(aux.rpx)
    rand!(aux.rpy)
    rand!(aux.rpz)
    aux.rvx .*= 0*sqrt(2 * integrator.kbT * integrator.ζG * dt)
    aux.rvy .*= 0*sqrt(2 * integrator.kbT * integrator.ζG * dt)
    aux.rvz .*= 0*sqrt(2 * integrator.kbT * integrator.ζG * dt)
    aux.rwx .*= 0*sqrt(2 * integrator.kbT * integrator.ζr * dt)
    aux.rwy .*= 0*sqrt(2 * integrator.kbT * integrator.ζr * dt)
    aux.rwz .*= 0*sqrt(2 * integrator.kbT * integrator.ζr * dt)

    # Update velocities
    integrator.u.n.vx .= integrator.a0 .* integrator.u.n.vx .+ integrator.a1 .* ( integrator.du.n.vx .+ aux.rvx )
    integrator.u.n.vy .= integrator.a0 .* integrator.u.n.vy .+ integrator.a1 .* ( integrator.du.n.vy .+ aux.rvy )
    integrator.u.n.vz .= integrator.a0 .* integrator.u.n.vz .+ integrator.a1 .* ( integrator.du.n.vz .+ aux.rvz )

    # Update angular velocities
    aux.λ .= -2 .* (integrator.u.n.wx .* integrator.u.n.px + integrator.u.n.wy .* integrator.u.n.py + integrator.u.n.wz .* integrator.u.n.pz) ./ (1 + integrator.ζr*dt/(2*integrator.I))

    aux.ax .= (aux.rpx + integrator.du.n.wx)
    aux.ay .= (aux.rpy + integrator.du.n.wy)
    aux.az .= (aux.rpz + integrator.du.n.wz)
    aux.au .= aux.ax .* integrator.u.n.px + aux.ay .* integrator.u.n.py + aux.az .* integrator.u.n.pz

    aux.wx .= integrator.b0 .* integrator.u.n.wx .+ integrator.b1 .* ( aux.ax .- aux.au .* integrator.u.n.px ) #+ aux.λ .* integrator.u.n.px
    aux.wy .= integrator.b0 .* integrator.u.n.wy .+ integrator.b1 .* ( aux.ay .- aux.au .* integrator.u.n.py ) #+ aux.λ .* integrator.u.n.py
    aux.wz .= integrator.b0 .* integrator.u.n.wz .+ integrator.b1 .* ( aux.az .- aux.au .* integrator.u.n.pz ) #+ aux.λ .* integrator.u.n.pz
    println(integrator.b0, " ", integrator.b1)
    println(aux.wx, " ", aux.wy, " ", aux.wz)

    aux.px .= integrator.u.n.px .+ aux.wx .* dt/2
    aux.py .= integrator.u.n.py .+ aux.wy .* dt/2
    aux.pz .= integrator.u.n.pz .+ aux.wz .* dt/2

    aux.wu .= aux.wx .* aux.px + aux.wy .* aux.py + aux.wz .* aux.pz
    integrator.u.n.wx .= aux.wx .- aux.wu .* aux.px
    integrator.u.n.wy .= aux.wy .- aux.wu .* aux.py
    integrator.u.n.wz .= aux.wz .- aux.wu .* aux.pz
    # println(integrator.u.n.wx, " ", integrator.u.n.wy, " ", integrator.u.n.wz)

    #Update positions
    integrator.u.n.x .= integrator.u.n.x .+ integrator.u.n.vx .* dt
    integrator.u.n.y .= integrator.u.n.y .+ integrator.u.n.vy .* dt
    integrator.u.n.z .= integrator.u.n.z .+ integrator.u.n.vz .* dt

    #Update polarities
    aux.px .= integrator.u.n.px .+ integrator.u.n.wx .* dt
    aux.py .= integrator.u.n.py .+ integrator.u.n.wy .* dt
    aux.pz .= integrator.u.n.pz .+ integrator.u.n.wz .* dt
    println(aux.px, " ", aux.py, " ", aux.pz)
    aux.p .= sqrt.(aux.px.^2 + aux.py.^2 + aux.pz.^2)
    integrator.u.n.px .= aux.px ./ aux.p
    integrator.u.n.py .= aux.py ./ aux.p
    integrator.u.n.pz .= aux.pz ./ aux.p
    println(integrator.u.n.px, " ", integrator.u.n.py, " ", integrator.u.n.pz, "\n")

    # Update time
    integrator.t += dt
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
    n = parameters.n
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

