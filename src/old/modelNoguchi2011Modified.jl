# using Pkg
# Pkg.activate(".")

using Symbolics
using StaticArrays

include("auxiliarAlgebra.jl")
include("auxiliarGeometry.jl")
include("auxiliarSymbolics.jl")

#############################################################################################################################################################

parametersBase = (
    σ = 1.0,                          #Rep diameter
    expB = exp(0.126),                #Rep multiplicative factor
    hard = 20,

    ε = 2.0,                        #Att strength
    n = 12,                           #Cutoff exponent
    rhoStar = 6.0,
    ktilt = 0.1,
    kbend = 0.0001,
    Cbd = 0.,
    D = 0.01,

    a = 3.715,

    sfpar = 0.25,
    sfper = 1,

    fAdh = 0.0,
    nAdh = 4,

    fAdhPolar = 0.0,

    kBorder = 0.,

    fAdhMedium = 0.0,
    fpAdhMedium = 0.0,

    γ = 1,
    γp = 1,

    # Derived parameters
    C = 0,
    rcut = 0.0,
    rcutRho = 0.0,
    rcc = 0.0,
    rga = 0.0,
    r = 0.0,
    radh = 0.0,

    # For boundaries
    xPeriodic = false,
    yPeriodic = false,
    zPeriodic = false,
    xMin = -50.0,
    yMin = -50.0,
    zMin = -50.0,
    xMax = 50.0,
    yMax = 50.0,
    zMax = 50.0
)

# xL::Union{TL,Nothing} = parametersBase.xPeriodic ? (parametersBase.xMin, parametersBase.xMax) : nothing
# yL::Union{TL,Nothing} = parametersBase.yPeriodic ? (parametersBase.yMin, parametersBase.yMax) : nothing
# zL::Union{TL,Nothing} = parametersBase.zPeriodic ? (parametersBase.zMin, parametersBase.zMax) : nothing

#Derived parameters
parametersBase = @set parametersBase.C = 0.25*log(1+exp(4*parametersBase.rhoStar))
parametersBase = @set parametersBase.rcut = 1.2*parametersBase.σ
parametersBase = @set parametersBase.rcutRho = 2.1*parametersBase.σ # 2.1
parametersBase = @set parametersBase.rcc = 3.0*parametersBase.σ
parametersBase = @set parametersBase.rga = 0.5*parametersBase.rcc 
parametersBase = @set parametersBase.r = 0.5*parametersBase.σ 
parametersBase = @set parametersBase.radh = 1.2*parametersBase.σ

dt = 0.00005#*parametersBase.σ/parametersBase.D

################################################################################################################################################

@variables x1 y1 z1 x2 y2 z2 
@variables px1 py1 pz1 px2 py2 pz2 
@variables σ expB rcut n hard sfper sfpar

SymP1 = (px1, py1, pz1)
SymP2 = (px2, py2, pz2)
SymP1n = SymP1 ./ sqrt(dotProd(SymP1, SymP1))
SymP2n = SymP2 ./ sqrt(dotProd(SymP2, SymP2))

SymR = sqrt( (x2 - x1)^2 + (y2 - y1)^2 + (z2 - z1)^2 )
SymRv = ( (x2 - x1), (y2 - y1), (z2 - z1) )
SymRn = ( (x2 - x1)/SymR, (y2 - y1)/SymR, (z2 - z1)/SymR )

SymRParv = sqrt(dotProd(SymRn, SymP1n)^2) .* SymRv
SymRParn = sqrt(dotProd(SymRn, SymP2n)^2) .* SymRn

SymRPerv = SymRv .- SymRParv
SymRPern = SymRn .- SymRParn

SymREffv = sqrt((sqrt(SymRPerv[1]^2+SymRPerv[2]^2+SymRPerv[3]^2)/sfper)^2 + (sqrt(SymRParv[1]^2+SymRParv[2]^2+SymRParv[3]^2)/sfpar)^2)
SymREffn = sqrt((sqrt(SymRPern[1]^2+SymRPern[2]^2+SymRPern[3]^2)/sfper)^2 + (sqrt(SymRParn[1]^2+SymRParn[2]^2+SymRParn[3]^2)/sfpar)^2)

SymVRep = expB*exp(-hard*(SymR/σ-1))*exp(1+1/((SymR/rcut)^n-1))

@symbolic_gradient_function!(
    SymVRep, 
    [x1, y1, z1, x2, y2, z2],
    [σ, expB, rcut, n, hard],
    dVRep
)

function dVRepParts(du, x1, y1, z1, x2, y2, z2, σ, expB, rcut, n, hard)
    if norm(x1-x2, y1-y2, z1-z2) < rcut
        dVRep(du, x1, y1, z1, x2, y2, z2, σ, expB, rcut, n, hard)
    else
        du .= 0
    end
    return
end

@variables ε rho rhoStar C

SymVAtt1 = ε*0.25*log(1 + exp(-4*(rho-rhoStar)))-C

@symbolic_gradient_function1(
    SymVAtt1, 
    [rho],
    [ε, rhoStar, C],
    dVAtt1
)

@variables a, rcutRho

SymVAtt2 = exp(a*(1+1/((SymREffv/rcutRho)^n-1)))

VAtt2 = build_function(
    SymVAtt2,
    x1, y1, z1, x2, y2, z2, px1, py1, pz1, px2, py2, pz2, a, n, rcutRho, sfper, sfpar;
    expression=Val{false}
)

VAtt2Parts(x1, y1, z1, x2, y2, z2, px1, py1, pz1, px2, py2, pz2, a, n, rcutRho, sfper, sfpar) = norm(x1-x2, y1-y2, z1-z2) < rcutRho ? VAtt2(x1, y1, z1, x2, y2, z2, px1, py1, pz1, px2, py2, pz2, a, n, rcutRho, sfper, sfpar) : 0.0

@symbolic_gradient_function!(
    SymVAtt2, 
    [x1, y1, z1, x2, y2, z2, px1, py1, pz1, px2, py2, pz2],
    [a, n, rcutRho, sfper, sfpar],
    dVAtt2
)

function dVAtt2Parts(du, x1, y1, z1, x2, y2, z2, px1, py1, pz1, px2, py2, pz2, a, n, rcutRho, sfper, sfpar)
    if norm(x1-x2, y1-y2, z1-z2) < rcutRho
        dVAtt2(du, x1, y1, z1, x2, y2, z2, px1, py1, pz1, px2, py2, pz2, a, n, rcutRho, sfper, sfpar)
    else
        du .= 0
    end
    return
end

@variables ktilt rga rcc

SymVTilt = ktilt/2*((dotProd(SymP1, SymRn))^2 + (dotProd(SymP2, SymRn))^2)*exp((SymR/rga)^2/((SymR/rcc)^n-1))

@symbolic_gradient_function!(
    SymVTilt, 
    [
        x1, y1, z1, x2, y2, z2, 
        px1, py1, pz1, px2, py2, pz2, 
    ],
    [
        ktilt, n, rga, rcc
    ],
    dVTilt
)

function dVTiltParts(du, x1, y1, z1, x2, y2, z2, px1, py1, pz1, px2, py2, pz2, ktilt, n, rga, rcc)
    if norm(x1-x2, y1-y2, z1-z2) < rcc
        dVTilt(du, x1, y1, z1, x2, y2, z2, px1, py1, pz1, px2, py2, pz2, ktilt, n, rga, rcc)
    else
        du .= 0
    end
    return
end

@variables kbend Cbd

SymVBend = kbend/2*((px1-px2-Cbd*SymRn[1])^2 + (py1-py2-Cbd*SymRn[2])^2 + (pz1-pz2-Cbd*SymRn[3])^2)*exp((SymR/rga)^2/((SymR/rcc)^n-1))

@symbolic_gradient_function!(
    SymVBend, 
    [
        x1, y1, z1, x2, y2, z2, 
        px1, py1, pz1, px2, py2, pz2, 
    ],
    [
        kbend, Cbd, n, rga, rcc
    ],
    dVBend
)

function dVBendParts(du, x1, y1, z1, x2, y2, z2, px1, py1, pz1, px2, py2, pz2, kbend, Cbd, n, rga, rcc)

    if norm(x1-x2, y1-y2, z1-z2) < rcc
        dVBend(du, x1, y1, z1, x2, y2, z2, px1, py1, pz1, px2, py2, pz2, kbend, Cbd, n, rga, rcc)
    else
        du .= 0
    end
    return
end

@variables fAdh radh nAdh

SymAdh = -fAdh/(1+(SymR/radh)^nAdh)

@symbolic_gradient_function!(
    SymAdh, 
    [x1, y1, z1, x2, y2, z2],
    [fAdh, radh, nAdh],
    dVAdh
)

@variables fAdhPolar radh nAdh

SymAdhPolar = -fAdhPolar/(1+(SymR/radh)^nAdh)*(-dotProd(SymP1, SymP2))

@symbolic_gradient_function!(
    SymAdhPolar, 
    [x1, y1, z1, x2, y2, z2, px1, py1, pz1, px2, py2, pz2],
    [fAdhPolar, radh, nAdh],
    dVAdhPolar
)

# @variables kBorder rtx rty rtz
# rt = (rtx, rty, rtz)

# SymVBorder1 = kBorder*(dotProd(SymP1, rt))^2

# @symbolic_gradient_function!(
#     SymVBorder1, 
#     [px1, py1, pz1, rtx, rty, rtz],
#     [kBorder],
#     dVBorder1
# )

# SymVBorder21 = SymRn
# @symbolic_gradient_function!(
#     SymVBorder21, 
#     [x1, y1, z1, x2, y2, z2],
#     dVBorder21_
# )

# function dVBorder21(du, x1, y1, z1, x2, y2, z2, rho, rhoStar)
#     dVBorder21_(du, x1, y1, z1, x2, y2, z2)
#     du .*= (rho-rhoStar)^2
#     return
# end

# dVBorder22_(rho, rhoStar) = 2*(rho-rhoStar)

# function dVBorder22(du, , y1, z1, x2, y2, z2, rho, rhoStar)
#     v = dVBorder22_(rho, rhoStar)
    
#     return
# end

#############################################################################################################

# Define Agent and Rules
agent = UnstructuredMesh(
    3, # number of spatial dimensions of the model

    # parameters of the agent (including id, x, y, z, already defined by default)
    n = Node(
        (
            px = Float64,
            py = Float64,
            pz = Float64,
            ρ = Float64,
            rtx = Float64,
            rty = Float64,
            rtz = Float64,
        )
    ),
)

@addSDE model=agent scope=mechanics function mechanics!(du,u,p,t)    
    
    p = p[1]
    xVec = MVector{7, Float64}(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    fRep = MVector{6, Float64}(0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    fAdh = MVector{6, Float64}(0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    fAdhPolar = MVector{12, Float64}(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    fTilt = MVector{12, Float64}(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    fBend = MVector{12, Float64}(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    rt = MVector{3, Float64}(0.0, 0.0, 0.0)
    rtMean = MVector{3, Float64}(0.0, 0.0, 0.0)
    n::Float64 = 0.0

    xL::Union{Tuple{Float64, Float64},Nothing} = parametersBase.xPeriodic ? (parametersBase.xMin, parametersBase.xMax) : nothing
    yL::Union{Tuple{Float64, Float64},Nothing} = parametersBase.yPeriodic ? (parametersBase.yMin, parametersBase.yMax) : nothing
    zL::Union{Tuple{Float64, Float64},Nothing} = parametersBase.zPeriodic ? (parametersBase.zMin, parametersBase.zMax) : nothing

    fMax = 0.0; fρMax = 0.0
    for i1 in 1:length(u.n.x)

        # Neighbors
        du.n.x[i1] = du.n.y[i1] = du.n.z[i1] = 0.0
        du.n.px[i1] = du.n.py[i1] = du.n.pz[i1] = 0.0
        u.n.ρ[i1] = 0.0

        # full = 0
        # cl = 0

        # for i2 in 1:length(u.n.x)
        #     if norm(u.n.x[i1]-u.n.x[i2], u.n.y[i1]-u.n.y[i2], u.n.z[i1]-u.n.z[i2]) < 3*p.σ
        #         full += 1
        #     end
        # end

        # for i2 in iterateNeighbors(u, :n, u.n.x[i1], u.n.y[i1], u.n.z[i1])
        #     if norm(u.n.x[i1]-u.n.x[i2], u.n.y[i1]-u.n.y[i2], u.n.z[i1]-u.n.z[i2]) < 3*p.σ
        #         cl += 1
        #     end
        # end

        # if full != cl
        #     println(full, " | ", cl)
        # end

    end

    for i1 in 1:length(u.n.x)

        rt .= 0.0

        for i2 in iterateNeighbors(u, :n, u.n.x[i1], u.n.y[i1], u.n.z[i1])
            
            if i1 >= i2
                continue
            end

            periodicPositionsDistance!(
                    xVec,
                    u.n.x[i1], u.n.y[i1], u.n.z[i1],
                    u.n.x[i2], u.n.y[i2], u.n.z[i2],
                    xL, yL, zL,
                    3*p.σ
                )

            x1 = xVec[1]; y1 = xVec[2]; z1 = xVec[3]
            x2 = xVec[4]; y2 = xVec[5]; z2 = xVec[6]
            r₁₂ = xVec[7]

            dVRepParts(
                fRep,
                x1, y1, z1, x2, y2, z2, p.σ, p.expB, p.rcut, p.n, p.hard
            )

            dVTiltParts(
                fTilt,
                x1, y1, z1, x2, y2, z2,
                u.n.px[i1], u.n.py[i1], u.n.pz[i1],
                u.n.px[i2], u.n.py[i2], u.n.pz[i2],
                p.ktilt, p.n, p.rga, p.rcc
            )
        #     # println("Tilt force between ", i1, " and ", i2, ": ", norm(fTilt.px1, fTilt.py1, fTilt.pz1), " | ", norm(fTilt.px2, fTilt.py2, fTilt.pz2))

            dVBendParts(
                fBend,
                x1, y1, z1, x2, y2, z2,
                u.n.px[i1], u.n.py[i1], u.n.pz[i1],
                u.n.px[i2], u.n.py[i2], u.n.pz[i2],
                p.kbend, p.Cbd, p.n, p.rga, p.rcc
            )

            dVAdh(
                fAdh,
                x1, y1, z1, x2, y2, z2,
                p.fAdh, p.radh, p.nAdh
            )

            dVAdhPolar(
                fAdhPolar,
                x1, y1, z1, x2, y2, z2,
                u.n.px[i1], u.n.py[i1], u.n.pz[i1],
                u.n.px[i2], u.n.py[i2], u.n.pz[i2],
                p.fAdhPolar, p.radh, p.nAdh
            )

            du.n.x[i1]  -= p.γ * ( fTilt[1] + fBend[1] + fRep[1] + fAdh[1] + fAdhPolar[1] )
            du.n.y[i1]  -= p.γ * ( fTilt[2] + fBend[2] + fRep[2] + fAdh[2] + fAdhPolar[2] )
            du.n.z[i1]  -= p.γ * ( fTilt[3] + fBend[3] + fRep[3] + fAdh[3] + fAdhPolar[3] )
            du.n.px[i1] -= p.γp * ( fTilt[7] + fBend[7] + fAdhPolar[7] )
            du.n.py[i1] -= p.γp * ( fTilt[8] + fBend[8] + fAdhPolar[8] )
            du.n.pz[i1] -= p.γp * ( fTilt[9] + fBend[9] + fAdhPolar[9] )

            du.n.x[i2]  -= p.γ * ( fTilt[4] + fBend[4] + fRep[4] + fAdh[4] + fAdhPolar[4] )
            du.n.y[i2]  -= p.γ * ( fTilt[5] + fBend[5] + fRep[5] + fAdh[5] + fAdhPolar[5] )
            du.n.z[i2]  -= p.γ * ( fTilt[6] + fBend[6] + fRep[6] + fAdh[6] + fAdhPolar[6] )
            du.n.px[i2] -= p.γp * ( fTilt[10] + fBend[10] + fAdhPolar[10] )
            du.n.py[i2] -= p.γp * ( fTilt[11] + fBend[11] + fAdhPolar[11] )
            du.n.pz[i2] -= p.γp * ( fTilt[12] + fBend[12] + fAdhPolar[12] )

            h_ = VAtt2Parts(
                x1, y1, z1, x2, y2, z2,
                u.n.px[i1], u.n.py[i1], u.n.pz[i1],
                u.n.px[i2], u.n.py[i2], u.n.pz[i2],
                p.a, p.n, p.rcutRho, p.sfpar, p.sfper
            )

            u.n.ρ[i1] += h_
            u.n.ρ[i2] += h_

        end

        fAtt1_::Float64 = dVAtt1(u.n.ρ[i1], p.ε, p.rhoStar, p.C)
        n = 0.0
        # println("ρ for particle ", i1, ": ", u.n.ρ[i1], " | fAtt1_: ", fAtt1_)
        for i2 in iterateNeighbors(u, :n, u.n.x[i1], u.n.y[i1], u.n.z[i1])
            
            if i1 == i2
                continue
            end

            periodicPositionsDistance!(
                    xVec,
                    u.n.x[i1], u.n.y[i1], u.n.z[i1],
                    u.n.x[i2], u.n.y[i2], u.n.z[i2],
                    xL, yL, zL,
                    3*p.σ
                )

            x1 = xVec[1]; y1 = xVec[2]; z1 = xVec[3]
            x2 = xVec[4]; y2 = xVec[5]; z2 = xVec[6]
            r₁₂ = xVec[7]

            h_ = VAtt2Parts(
                x1, y1, z1, x2, y2, z2,
                u.n.px[i1], u.n.py[i1], u.n.pz[i1],
                u.n.px[i2], u.n.py[i2], u.n.pz[i2],
                p.a, p.n, p.rcutRho, p.sfpar, p.sfper
            )
            rt[1] += (x1-x2)/r₁₂*h_
            rt[2] += (y1-y2)/r₁₂*h_
            rt[3] += (z1-z2)/r₁₂*h_
            n += h_
            rtMean[1] = rt[1]/n
            rtMean[2] = rt[2]/n
            rtMean[3] = rt[3]/n

            dVAtt2Parts(
                fAdhPolar,
                x1, y1, z1, x2, y2, z2,
                u.n.px[i1], u.n.py[i1], u.n.pz[i1],
                u.n.px[i2], u.n.py[i2], u.n.pz[i2],
                p.a, p.n, p.rcutRho, p.sfpar, p.sfper
            )

        # #     # println("Attractive force between ", i1, " and ", i2, ": ", norm(fAtt1_ * fAtt2.x1, fAtt1_ * fAtt2.y1, fAtt1_ * fAtt2.z1), " | ", norm(fAtt1_ * fAtt2.x2, fAtt1_ * fAtt2.y2, fAtt1_ * fAtt2.z2))

            du.n.x[i1] -= p.γ * ( fAtt1_ * fAdhPolar[1] )
            du.n.y[i1] -= p.γ * ( fAtt1_ * fAdhPolar[2] )
            du.n.z[i1] -= p.γ * ( fAtt1_ * fAdhPolar[3] )
            du.n.x[i2] -= p.γ * ( fAtt1_ * fAdhPolar[4] )
            du.n.y[i2] -= p.γ * ( fAtt1_ * fAdhPolar[5] )
            du.n.z[i2] -= p.γ * ( fAtt1_ * fAdhPolar[6] )
            # du.n.px[i1] -= p.γ * ( fAtt1_ * fAdhPolar[7] )
            # du.n.py[i1] -= p.γ * ( fAtt1_ * fAdhPolar[8] )
            # du.n.pz[i1] -= p.γ * ( fAtt1_ * fAdhPolar[9] )
            # du.n.px[i2] -= p.γ * ( fAtt1_ * fAdhPolar[10] )
            # du.n.py[i2] -= p.γ * ( fAtt1_ * fAdhPolar[11] )
            # du.n.pz[i2] -= p.γ * ( fAtt1_ * fAdhPolar[12] )
        end

        # println(n, " ", fAtt1_)

        # Border forces

        du.n.px[i1] -= p.γp * ( p.kBorder*fAtt1_*rtMean[1] )
        du.n.py[i1] -= p.γp * ( p.kBorder*fAtt1_*rtMean[2] )
        du.n.pz[i1] -= p.γp * ( p.kBorder*fAtt1_*rtMean[3] )

        #Interaction medium
        dVRepParts(
            fRep,
            xVec[1], xVec[2], xVec[3], 
            xVec[1], xVec[2], -p.σ, 
            p.σ, p.expB, p.rcut, p.n, p.hard
        )
        du.n.z[i1] -= fRep[3]
        if du.n.z[i1] < -p.σ/2
            du.n.z[i1] += p.γ * ( p.fAdhMedium*(du.n.z[i1]-(-p.σ/2)) )
            du.n.pz[i1] -= p.γp * ( p.fpAdhMedium )
        end

    end

    # println("Max force: ", fMax, " | Max hydro force: ", fρMax, " | Max ρ: ", maximum(u.n.ρ), " | Min ρ: ", minimum(u.n.ρ))

end function noise!(du,u,p,t)

    p = p[1]
    
    for i in 1:length(u.n.x)
        du.n.x[i] = sqrt(2*p.D)
        du.n.y[i] = sqrt(2*p.D)
        du.n.z[i] = sqrt(2*p.D)
        du.n.px[i] = sqrt(2*p.D)
        du.n.py[i] = sqrt(2*p.D)
        du.n.pz[i] = sqrt(2*p.D)
    end

end

@addRule model=agent scope=update function updatePolarities!(uNew, u, p, t)

    p = p[1]

    for i in 1:length(u.n.x)

        # Periodic Conditions
        uNew.n.x[i] = periodic(u.n.x[i], p.xMin, p.xMax)
        uNew.n.y[i] = periodic(u.n.y[i], p.yMin, p.yMax)
        uNew.n.z[i] = periodic(u.n.z[i], p.zMin, p.zMax)

        m = euclideanDistance3D(0.0, 0.0, 0.0, u.n.px[i], u.n.py[i], u.n.pz[i])
        if !(m > 1.1)
            # Normalize polarization
            px, py, pz = normalizeVector3D(u.n.px[i], u.n.py[i], u.n.pz[i])
            uNew.n.px[i] = px
            uNew.n.py[i] = py
            uNew.n.pz[i] = pz
        end
    end
end