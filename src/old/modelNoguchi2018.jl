# using Pkg
# Pkg.activate(".")

using Symbolics

include("auxiliarAlgebra.jl")
include("auxiliarGeometry.jl")
include("auxiliarSymbolics.jl")

#############################################################################################################################################################

dt = 0.005

parametersBase = (
    σ = 1.0,
    ε = 2.0,
    rhoStar = 14.0,
    n = 6,
    ktilt = 0.0,
    kbend = 0.0,
    Cbd = 0.0,
    D = 0.001,
    r=0.6,
    xPeriodic = true,
    yPeriodic = true,
    zPeriodic = true,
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
@variables σ

SymP1 = (px1, py1, pz1)
SymP2 = (px2, py2, pz2)

SymR = sqrt( (x2 - x1)^2 + (y2 - y1)^2 + (z2 - z1)^2 )
SymRn = ( (x2 - x1)/SymR, (y2 - y1)/SymR, (z2 - z1)/SymR )

SymVRep = exp(-2*(SymR/σ-1))

@symbolic_gradient_function(
    SymVRep, 
    [x1, y1, z1, x2, y2, z2],
    [σ],
    dVRep
)

dVRepParts(x1, y1, z1, x2, y2, z2, σ) = norm(x1-x2, y1-y2, z1-z2) < 2.4 * σ ? dVRep(x1, y1, z1, x2, y2, z2, σ) : (x1=0.0, y1=0.0, z1=0.0, x2=0.0, y2=0.0, z2=0.0)

@variables ε rho rhoStar

SymVAtt = ε*0.25*log(1 + exp(-4*(rho-rhoStar)))-0.25*log(1+exp(4*rhoStar))

@symbolic_gradient_function(
    SymVAtt, 
    [rho],
    [ε, rhoStar],
    dVAtt1
)

@variables A, rCut, n

SymFCut = exp(log(2)*((2.4/1.9)^n-1)*(1+1/(SymR/(2.4*σ))^n-1))

VAtt2 = build_function(
    SymFCut,
    x1, y1, z1, x2, y2, z2, σ, n,
    expression=Val{false}
)

VAtt2Parts(x1, y1, z1, x2, y2, z2, σ, n) = norm(x1-x2, y1-y2, z1-z2) < 2.4 * σ ? VAtt2(x1, y1, z1, x2, y2, z2, σ, n) : (x1=0.0, y1=0.0, z1=0.0, x2=0.0, y2=0.0, z2=0.0)

@symbolic_gradient_function(
    SymVAtt, 
    [x1, y1, z1, x2, y2, z2],
    [σ, n],
    dVAtt2
)

dVAtt2Parts(x1, y1, z1, x2, y2, z2, σ, n) = norm(x1-x2, y1-y2, z1-z2) < 2.4 * σ ? dVAtt2(x1, y1, z1, x2, y2, z2, σ, n) : (x1=0.0, y1=0.0, z1=0.0, x2=0.0, y2=0.0, z2=0.0)

@variables ktilt

SymXe1 = (x1 + px1, y1 + py1, z1 + pz1)
SymXe2 = (x2 + px2, y2 + py2, z2 + pz2)
SymRe = sqrt( (SymXe1[1] - SymXe2[1])^2 + (SymXe1[2] - SymXe2[2])^2 + (SymXe1[3] - SymXe2[3])^2 )
SymVTilt = ktilt*((dotProd(SymP1, SymRn))^2 + (dotProd(SymP2, SymRn))^2)#*exp((SymRe/(1.5*σ))^2/((SymRe/(3*σ))^n-1))

@symbolic_gradient_function(
    SymVTilt, 
    [
        x1, y1, z1, x2, y2, z2, 
        px1, py1, pz1, px2, py2, pz2, 
    ],
    [
        ktilt, σ, n
    ],
    dVTilt
)

dVTiltParts(x1, y1, z1, x2, y2, z2, px1, py1, pz1, px2, py2, pz2, ktilt, σ, n) = norm(x1-x2, y1-y2, z1-z2) < 3 * σ ? dVTilt(x1, y1, z1, x2, y2, z2, px1, py1, pz1, px2, py2, pz2, ktilt, σ, n) : (x1=0.0, y1=0.0, z1=0.0, px1=0.0, py1=0.0, pz1=0.0, x2=0.0, y2=0.0, z2=0.0, px2=0.0, py2=0.0, pz2=0.0)

@variables kbend Cbd

SymVBend = kbend*((px1-px2-Cbd*SymRn[1])^2 + (py1-py2-Cbd*SymRn[2])^2 + (pz1-pz2-Cbd*SymRn[3])^2)*exp((SymR/(1.5*σ))^2/((SymRe/(3*σ))^n-1))

@symbolic_gradient_function(
    SymVBend, 
    [
        x1, y1, z1, x2, y2, z2, 
        px1, py1, pz1, px2, py2, pz2, 
    ],
    [
        kbend, Cbd, σ, n
    ],
    dVBend
)

dVBendParts(x1, y1, z1, x2, y2, z2, px1, py1, pz1, px2, py2, pz2, kbend, Cbd, σ, n) = norm(x1-x2, y1-y2, z1-z2) < 3 * σ ? dVBend(x1, y1, z1, x2, y2, z2, px1, py1, pz1, px2, py2, pz2, kbend, Cbd, σ, n) : (x1=0.0, y1=0.0, z1=0.0, x2=0.0, y2=0.0, z2=0.0, px1=0.0, py1=0.0, pz1=0.0, px2=0.0, py2=0.0, pz2=0.0)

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
        )
    ),
)

@addSDE model=agent scope=mechanics function mechanics!(du,u,p,t)    
    
    p = p[1]

    fMax = 0.0; fρMax = 0.0
    for i1 in 1:length(u.n.x)

        # Neighbors
        du.n.x[i1] = du.n.y[i1] = du.n.z[i1] = 0.0
        du.n.px[i1] = du.n.py[i1] = du.n.pz[i1] = 0.0
        u.n.ρ[i1] = 0.0
    end

    for i1 in 1:length(u.n.x)

        for i2 in iterateNeighbors(u, :n, u.n.x[i1], u.n.y[i1], u.n.z[i1])
            
            if i1 >= i2
                continue
            end

            x1, y1, z1, x2, y2, z2, r₁₂ = periodicPositionsDistance(
                    u.n.x[i1], u.n.y[i1], u.n.z[i1],
                    u.n.x[i2], u.n.y[i2], u.n.z[i2],
                    p.xPeriodic ? (p.xMin, p.xMax) : nothing,
                    p.yPeriodic ? (p.yMin, p.yMax) : nothing,
                    p.zPeriodic ? (p.zMin, p.zMax) : nothing,
                    3*p.σ
                )

            fRep = dVRepParts(
                x1, y1, z1, x2, y2, z2, p.σ
            )

            fTilt = dVTiltParts(
                x1, y1, z1, x2, y2, z2,
                u.n.px[i1], u.n.py[i1], u.n.pz[i1],
                u.n.px[i2], u.n.py[i2], u.n.pz[i2],
                p.ktilt, p.σ, p.n
            )
            # println("Tilt force between ", i1, " and ", i2, ": ", norm(fTilt.px1, fTilt.py1, fTilt.pz1), " | ", norm(fTilt.px2, fTilt.py2, fTilt.pz2))

            fBend = dVBendParts(
                x1, y1, z1, x2, y2, z2,
                u.n.px[i1], u.n.py[i1], u.n.pz[i1],
                u.n.px[i2], u.n.py[i2], u.n.pz[i2],
                p.kbend, p.Cbd, p.σ, p.n
            )

            du.n.x[i1]  -= fTilt.x1 + fBend.x1 + fRep.x1
            du.n.y[i1]  -= fTilt.y1 + fBend.y1 + fRep.y1
            du.n.z[i1]  -= fTilt.z1 + fBend.z1 + fRep.z1
            du.n.px[i1] -= fTilt.px1 + fBend.px1
            du.n.py[i1] -= fTilt.py1 + fBend.py1
            du.n.pz[i1] -= fTilt.pz1 + fBend.pz1

            du.n.x[i2]  -= fTilt.x2 + fBend.x2 + fRep.x2
            du.n.y[i2]  -= fTilt.y2 + fBend.y2 + fRep.y2
            du.n.z[i2]  -= fTilt.z2 + fBend.z2 + fRep.z2
            du.n.px[i2] -= fTilt.px2 + fBend.px2
            du.n.py[i2] -= fTilt.py2 + fBend.py2
            du.n.pz[i2] -= fTilt.pz2 + fBend.pz2

            u.n.ρ[i1] += VAtt2(
                x1, y1, z1, x2, y2, z2,
                p.σ, p.n
            )

        end

        fAtt1_ = dVAtt1(u.n.ρ[i1], p.ε, p.rhoStar).rho
        for i2 in iterateNeighbors(u, :n, u.n.x[i1], u.n.y[i1], u.n.z[i1])
            
            if i1 == i2
                continue
            end

            x1, y1, z1, x2, y2, z2, r₁₂ = periodicPositionsDistance(
                    u.n.x[i1], u.n.y[i1], u.n.z[i1],
                    u.n.x[i2], u.n.y[i2], u.n.z[i2],
                    p.xPeriodic ? (p.xMin, p.xMax) : nothing,
                    p.yPeriodic ? (p.yMin, p.yMax) : nothing,
                    p.zPeriodic ? (p.zMin, p.zMax) : nothing,
                    3*p.σ
                )

            fAtt2 = dVAtt2Parts(
                x1, y1, z1, x2, y2, z2,
                p.σ, p.n
            )

            du.n.x[i1] -= fAtt1_ * fAtt2.x1
            du.n.y[i1] -= fAtt1_ * fAtt2.y1
            du.n.z[i1] -= fAtt1_ * fAtt2.z1
            du.n.x[i2] -= fAtt1_ * fAtt2.x2
            du.n.y[i2] -= fAtt1_ * fAtt2.y2
            du.n.z[i2] -= fAtt1_ * fAtt2.z2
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