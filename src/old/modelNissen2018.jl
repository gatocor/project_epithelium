using Pkg
using Symbolics
Pkg.activate(".")

include("auxiliarAlgebra.jl")
include("auxiliarGeometry.jl")
include("auxiliarSymbolics.jl")

#############################################################################################################################################################

dt = 0.1

parametersBase = (
    β = 5,
    λ1 = .5,
    λ2 = .5,
    λ3 = .0,
    γ = 1.0,
    γp = 1.0,
    γq = 1.0,
    r = 1.0,
    dMax = 2.5,
    D = 0.1,
    Dp = 0.1,
    Dq = 0.1,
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

#############################################################################################################################################################

@variables x1 y1 z1 x2 y2 z2 px1 py1 pz1 px2 py2 pz2 qx1 qy1 qz1 qx2 qy2 qz2
@variables β λ1 λ2 λ3

SymP1 = (px1, py1, pz1)
SymP2 = (px2, py2, pz2)
SymQ1 = (qx1, qy1, qz1)
SymQ2 = (qx2, qy2, qz2)

SymR = sqrt( (x2 - x1)^2 + (y2 - y1)^2 + (z2 - z1)^2 )
SymRn = ( (x2 - x1)/SymR, (y2 - y1)/SymR, (z2 - z1)/SymR )

SymS1 = dotProd(crossProd(SymP1, SymRn), crossProd(SymP2, SymRn))
SymS2 = dotProd(crossProd(SymP1, SymQ1), crossProd(SymP2, SymQ2))
SymS3 = dotProd(crossProd(SymQ1, SymRn), crossProd(SymQ2, SymRn))
SymS = λ1 * SymS1 + λ2 * SymS2 + λ3 * SymS3

SymV = exp(-SymR) - SymS * exp(-SymR/β)

@symbolic_gradient_function(SymV, 
    [
        x1, y1, z1, x2, y2, z2, 
        px1, py1, pz1, px2, py2, pz2, 
        qx1, qy1, qz1, qx2, qy2, qz2
    ],
    [
        β,
        λ1, λ2, λ3
    ],
    dV
)

#############################################################################################################################################################

# Define Agent and Rules
agent = UnstructuredMesh(
    3, # number of spatial dimensions of the model

    # parameters of the agent (including id, x, y, z, already defined by default)
    propertiesNode = (
        # Polarities
        px = Float64,
        py = Float64,
        pz = Float64,
        qx = Float64,
        qy = Float64,
        qz = Float64,
    ),
)

periodic(x, xMin, xMax) = x < xMin ? periodic(xMax - (xMin-x), xMin, xMax) : (x > xMax ? periodic(xMin + (x - xMax), xMin, xMax) : x)
periodic(x, xMin, xMax, r) = x < xMin + r ? xMax + (x-xMin) : (x > xMax - r ? xMin - (xMax-x) : x)

function periodicPositionsDistance(
        x1, y1, z1,
        x2, y2, z2,
        xLims,
        yLims,
        zLims,
        r
    )

    r₁₂ = euclideanDistance3D(x1, y1, z1, x2, y2, z2)

    x1p = xLims === nothing ? x1 : periodic(x1, xLims[1], xLims[2], r)
    y1p = yLims === nothing ? y1 : periodic(y1, yLims[1], yLims[2], r)
    z1p = zLims === nothing ? z1 : periodic(z1, zLims[1], zLims[2], r)

    r₁₂p1 = euclideanDistance3D(x1p, y1p, z1p, x2, y2, z2)

    x2p = xLims === nothing ? x2 : periodic(x2, xLims[1], xLims[2], r)
    y2p = yLims === nothing ? y2 : periodic(y2, yLims[1], yLims[2], r)
    z2p = zLims === nothing ? z2 : periodic(z2, zLims[1], zLims[2], r)

    r₁₂p2 = euclideanDistance3D(x1, y1, z1, x2p, y2p, z2p)

    posRMin = argmin((r₁₂, r₁₂p1, r₁₂p2))

    if posRMin == 1
        return x1, y1, z1, x2, y2, z2, r₁₂
    elseif posRMin == 2
        return x1p, y1p, z1p, x2, y2, z2, r₁₂p1
    else
        return x1, y1, z1, x2p, y2p, z2p, r₁₂p2
    end

end

@addSDE model=agent scope=mechanics function mechanics!(du,u,p,t)    
    
    p = p[1]

    for i1 in 1:length(u.n.x)

        # Neighbors
        du.n.x[i1] = du.n.y[i1] = du.n.z[i1] = 0.0
        du.n.px[i1] = du.n.py[i1] = du.n.pz[i1] = 0.0
        du.n.qx[i1] = du.n.qy[i1] = du.n.qz[i1] = 0.0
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

            f = dV(
                x1, y1, z1, x2, y2, z2,
                u.n.px[i1], u.n.py[i1], u.n.pz[i1], 
                u.n.px[i2], u.n.py[i2], u.n.pz[i2],
                u.n.qx[i1], u.n.qy[i1], u.n.qz[i1],
                u.n.qx[i2], u.n.qy[i2], u.n.qz[i2],
                p.β, p.λ1, p.λ2, p.λ3
            )

            du.n.x[i1] -= p.γ * f.x1
            du.n.y[i1] -= p.γ * f.y1
            du.n.z[i1] -= p.γ * f.z1
            du.n.px[i1] -= p.γp * f.px1
            du.n.py[i1] -= p.γp * f.py1
            du.n.pz[i1] -= p.γp * f.pz1
            du.n.qx[i1] -= p.γq * f.qx1
            du.n.qy[i1] -= p.γq * f.qy1
            du.n.qz[i1] -= p.γq * f.qz1

        end

    end

end function noise!(du,u,p,t)

    p = p[1]
    
    for i in 1:length(u.n.x)
        du.n.x[i] = sqrt(2*p.D)
        du.n.y[i] = sqrt(2*p.D)
        du.n.z[i] = sqrt(2*p.D)
        du.n.px[i] = sqrt(2*p.Dp)
        du.n.py[i] = sqrt(2*p.Dp)
        du.n.pz[i] = sqrt(2*p.Dp)
        du.n.qx[i] = sqrt(2*p.Dq)
        du.n.qy[i] = sqrt(2*p.Dq)
        du.n.qz[i] = sqrt(2*p.Dq)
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
        m = euclideanDistance3D(0.0, 0.0, 0.0, u.n.qx[i], u.n.qy[i], u.n.qz[i])
        if !(m ≈ 1.)
            # Normalize polarization
            qx, qy, qz = normalizeVector3D(u.n.qx[i], u.n.qy[i], u.n.qz[i])
            uNew.n.qx[i] = qx
            uNew.n.qy[i] = qy
            uNew.n.qz[i] = qz
        end
    end
end