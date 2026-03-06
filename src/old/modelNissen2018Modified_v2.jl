using Pkg
Pkg.activate(".")
using Symbolics
using CellBasedModels

include("auxiliarAlgebra.jl")
include("auxiliarGeometry.jl")
include("auxiliarSymbolics.jl")

#############################################################################################################################################################

dt = 0.01

parametersBase = (
    fRep = 10,#100.0
    fAtr = 0.1,
    fρ = 0.1,
    D = 0.01,
    Dp = 0.01,
    Dq = 0.01,
    na = 2,#20
    ra = 2.5,
    # λ1 = 1.,
    # λ2 = .0,
    # λ3 = .0,
    γ = 1.0,
    γp = 1.0,
    # γq = 1.0,
    r = 1.0,
    dMax = 3.0,
    ρ0 = 4.5,
    Kρ = 2.5,
    nρ = 10,
    Kθ = 0.8,
    nθ = 10,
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

################################################################################################################################################

@variables x1 y1 z1 x2 y2 z2 
@variables px1 py1 pz1 px2 py2 pz2 
# @variables qx1 qy1 qz1 qx2 qy2 qz2
# @variables λ1 λ2 λ3 
@variables na ra

SymP1 = (px1, py1, pz1)
SymP2 = (px2, py2, pz2)
# SymQ1 = (qx1, qy1, qz1)
# SymQ2 = (qx2, qy2, qz2)

SymR = sqrt( (x2 - x1)^2 + (y2 - y1)^2 + (z2 - z1)^2 )
SymRn = ( (x2 - x1)/SymR, (y2 - y1)/SymR, (z2 - z1)/SymR )

SymS1 = dotProd(crossProd(SymP1, SymRn), crossProd(SymP2, SymRn))
# SymS2 = dotProd(crossProd(SymP1, SymQ1), crossProd(SymP2, SymQ2))
# SymS3 = dotProd(crossProd(SymQ1, SymRn), crossProd(SymQ2, SymRn))
SymS = SymS1#λ1 * SymS1 + λ2 * SymS2 + λ3 * SymS3

SymVRep = -(SymR - 2)^3 - 1
SymVAtr = -SymS/(1+(SymR/ra)^na)

@variables Kρ nρ Kθ nθ

@symbolic_gradient_function(
    SymVRep, 
    [x1, y1, z1, x2, y2, z2],
    [],
    dVRep
)
@symbolic_gradient_function(SymVAtr, 
    [
        x1, y1, z1, x2, y2, z2, 
        px1, py1, pz1, px2, py2, pz2, 
        # qx1, qy1, qz1, qx2, qy2, qz2
    ],
    [
        # λ1, λ2, λ3, 
        na, ra
    ],
    dVAtr
)

dR(x₁, y₁, z₁, x₂, y₂, z₂) = normalizeVector3D(
    x₁ - x₂,
    y₁ - y₂,
    z₁ - z₂
)

# SymDensity = 1
# SymDensity = S1
SymDensity = norm(crossProd(SymP1, SymRn))^nθ/(Kθ^nθ+norm(crossProd(SymP1, SymRn))^nθ)
SymSigmoid = SymDensity/(1+(SymR/Kρ)^nρ)

sigmoid = Symbolics.build_function(
                SymSigmoid,
                    x1, y1, z1, x2, y2, z2, 
                    px1, py1, pz1, px2, py2, pz2, 
                    # qx1, qy1, qz1, qx2, qy2, qz2, 
                    # λ1, λ2, λ3, 
                    Kρ, nρ, Kθ, nθ,
                expression = Val(false),
            )

@symbolic_gradient_function(SymSigmoid, 
    [
        x1, y1, z1, x2, y2, z2, 
        px1, py1, pz1, px2, py2, pz2, 
        # qx1, qy1, qz1, qx2, qy2, qz2
    ],
    [
        # λ1, λ2, λ3, 
        Kρ, nρ, Kθ, nθ
    ],
    dSigmoid
)

quadratic(x, ρ0) = (x-ρ0)^2
dQuadratic(x, ρ0) = 2*(x-ρ0)

halfCubic(x, ρ0) = x > ρ0 ? 0 : -(x-ρ0)^3
dHalfCubic(x, ρ0) = x > ρ0 ? 0 : -3*(x-ρ0)^2

#############################################################################################################

# Define Agent and Rules
agent = UnstructuredMesh(
    3, # number of spatial dimensions of the model

    # parameters of the agent (including id, x, y, z, already defined by default)
    propertiesNode = (
        # Polarities
        px = Float64,
        py = Float64,
        pz = Float64,
        # qx = Float64,
        # qy = Float64,
        # qz = Float64,
        ρ = Float64,
    ),
)

@addSDE model=agent scope=mechanics function mechanics!(du,u,p,t)    
    
    p = p[1]

    for i1 in 1:length(u.n.x)

        # Neighbors
        du.n.x[i1] = du.n.y[i1] = du.n.z[i1] = 0.0
        du.n.px[i1] = du.n.py[i1] = du.n.pz[i1] = 0.0
        # du.n.qx[i1] = du.n.qy[i1] = du.n.qz[i1] = 0.0
        u.n.ρ[i1] = 0.0
    end

    fMax = 0.0; fρMax = 0.0
    for i1 in 1:length(u.n.x)

        for i2 in 1:length(u.n.x)
            
            if i1 == i2
                continue
            end

            x1, y1, z1, x2, y2, z2, r₁₂ = periodicPositionsDistance(
                    u.n.x[i1], u.n.y[i1], u.n.z[i1],
                    u.n.x[i2], u.n.y[i2], u.n.z[i2],
                    p.xPeriodic ? (p.xMin, p.xMax) : nothing,
                    p.yPeriodic ? (p.yMin, p.yMax) : nothing,
                    p.zPeriodic ? (p.zMin, p.zMax) : nothing,
                    p.dMax
                )

            if r₁₂ > p.dMax
                continue
            end

            if r₁₂ < 2
                f = dVRep(
                    x1, y1, z1, x2, y2, z2
                )

                du.n.x[i1] -= p.γ * p.fRep * f.x1
                du.n.y[i1] -= p.γ * p.fRep * f.y1
                du.n.z[i1] -= p.γ * p.fRep * f.z1

                du.n.x[i2] -= p.γ * p.fRep * f.x2
                du.n.y[i2] -= p.γ * p.fRep * f.y2
                du.n.z[i2] -= p.γ * p.fRep * f.z2
            end

            f = dVAtr(
                x1, y1, z1, x2, y2, z2,
                u.n.px[i1], u.n.py[i1], u.n.pz[i1], u.n.px[i2], u.n.py[i2], u.n.pz[i2],
                # u.n.qx[i1], u.n.qy[i1], u.n.qz[i1], u.n.qx[i2], u.n.qy[i2], u.n.qz[i2],
                # p.λ1, p.λ2, p.λ3, 
                p.na, p.ra
            )
            # println(f)
            fMax = max(fMax, abs(f.x1), abs(f.y1), abs(f.z1))

            du.n.x[i1] -= p.γ * p.fAtr * f.x1
            du.n.y[i1] -= p.γ * p.fAtr * f.y1
            du.n.z[i1] -= p.γ * p.fAtr * f.z1
            du.n.px[i1] -= p.γp * p.fAtr * f.px1
            du.n.py[i1] -= p.γp * p.fAtr * f.py1
            du.n.pz[i1] -= p.γp * p.fAtr * f.pz1
            # du.n.qx[i1] -= p.γq * p.fAtr * f.qx1
            # du.n.qy[i1] -= p.γq * p.fAtr * f.qy1
            # du.n.qz[i1] -= p.γq * p.fAtr * f.qz1

            du.n.x[i2] -= p.γ * p.fAtr * f.x2
            du.n.y[i2] -= p.γ * p.fAtr * f.y2
            du.n.z[i2] -= p.γ * p.fAtr * f.z2
            du.n.px[i2] -= p.γp * p.fAtr * f.px2
            du.n.py[i2] -= p.γp * p.fAtr * f.py2
            du.n.pz[i2] -= p.γp * p.fAtr * f.pz2
            # du.n.qx[i2] -= p.γq * p.fAtr * f.qx2
            # du.n.qy[i2] -= p.γq * p.fAtr * f.qy2
            # du.n.qz[i2] -= p.γq * p.fAtr * f.qz2

            # Multibody hydrophobic interaction
            u.n.ρ[i1] += sigmoid(
                x1, y1, z1, x2, y2, z2,
                u.n.px[i1], u.n.py[i1], u.n.pz[i1], u.n.px[i2], u.n.py[i2], u.n.pz[i2], 
                # u.n.qx[i1], u.n.qy[i1], u.n.qz[i1], u.n.qx[i2], u.n.qy[i2], u.n.qz[i2], 
                # p.λ1, p.λ2, p.λ3, 
                p.Kρ, p.nρ, p.Kθ, p.nθ
            )

        end

        dHydro_ = p.fρ * dHalfCubic(u.n.ρ[i1], p.ρ0)
        for i2 in 1:length(u.n.x)

            if i1 == i2
                continue
            end

            x1, y1, z1, x2, y2, z2, r₁₂ = periodicPositionsDistance(
                    u.n.x[i1], u.n.y[i1], u.n.z[i1],
                    u.n.x[i2], u.n.y[i2], u.n.z[i2],
                    p.xPeriodic ? (p.xMin, p.xMax) : nothing,
                    p.yPeriodic ? (p.yMin, p.yMax) : nothing,
                    p.zPeriodic ? (p.zMin, p.zMax) : nothing,
                    p.dMax
                )

            if r₁₂ > p.dMax
                continue
            end

            f = dSigmoid(
                x1, y1, z1, x2, y2, z2, 
                u.n.px[i1], u.n.py[i1], u.n.pz[i1], u.n.px[i2], u.n.py[i2], u.n.pz[i2], 
                # u.n.qx[i1], u.n.qy[i1], u.n.qz[i1], u.n.qx[i2], u.n.qy[i2], u.n.qz[i2], 
                # p.λ1, p.λ2, p.λ3, 
                p.Kρ, p.nρ, p.Kθ, p.nθ
            )
            fρMax = max(fρMax, abs(f.x1), abs(f.y1), abs(f.z1))

            du.n.x[i1] -= dHydro_ * f.x1
            du.n.y[i1] -= dHydro_ * f.y1
            du.n.z[i1] -= dHydro_ * f.z1
            du.n.px[i1] -= dHydro_ * f.px1
            du.n.py[i1] -= dHydro_ * f.py1
            du.n.pz[i1] -= dHydro_ * f.pz1
            # du.n.qx[i1] -= dHydro_ * f.qx1
            # du.n.qy[i1] -= dHydro_ * f.qy1
            # du.n.qz[i1] -= dHydro_  * f.qz1

            du.n.x[i2] -= dHydro_ * f.x2
            du.n.y[i2] -= dHydro_ * f.y2
            du.n.z[i2] -= dHydro_ * f.z2
            du.n.px[i2] -= dHydro_ * f.px2
            du.n.py[i2] -= dHydro_ * f.py2
            du.n.pz[i2] -= dHydro_ * f.pz2
            # du.n.qx[i2] -= dHydro_ * f.qx2
            # du.n.qy[i2] -= dHydro_ * f.qy2
            # du.n.qz[i2] -= dHydro_ * f.qz2

        end

    end

    # println("Max force: ", fMax, " | Max hydro force: ", fρMax, " | Max ρ: ", maximum(u.n.ρ), " | Min ρ: ", minimum(u.n.ρ))

end function noise!(du,u,p,t)

    p = p[1]
    
    for i in 1:length(u.n.x)
        du.n.x[i] = sqrt(2*p.D)
        du.n.y[i] = sqrt(2*p.D)
        du.n.z[i] = sqrt(2*p.D)
        du.n.px[i] = sqrt(2*p.Dp)
        du.n.py[i] = sqrt(2*p.Dp)
        du.n.pz[i] = sqrt(2*p.Dp)
        # du.n.qx[i] = sqrt(2*p.Dq)
        # du.n.qy[i] = sqrt(2*p.Dq)
        # du.n.qz[i] = sqrt(2*p.Dq)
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
        if !(m ≈ 1.)
            # Normalize polarization
            px, py, pz = normalizeVector3D(u.n.px[i], u.n.py[i], u.n.pz[i])
            uNew.n.px[i] = px
            uNew.n.py[i] = py
            uNew.n.pz[i] = pz
        end
        # m = euclideanDistance3D(0.0, 0.0, 0.0, u.n.qx[i], u.n.qy[i], u.n.qz[i])
        # if !(m ≈ 1.)
        #     # Normalize polarization
        #     qx, qy, qz = normalizeVector3D(u.n.qx[i], u.n.qy[i], u.n.qz[i])
        #     uNew.n.qx[i] = qx
        #     uNew.n.qy[i] = qy
        #     uNew.n.qz[i] = qz
        # end
    end
end