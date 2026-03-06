# %% Activate project and packages
include("auxiliarAlgebra.jl")
include("forcesDrouffe1991.jl")

parameters = (
    fA = 10.0,
    r = 1.0,
    nR = 8,
    a = 0.75,
    b = 0.25,
    c = 0.8,
    fB = 1.5,
    KB = 2.0,
    nB = 4,
    α = 1,
    fC = 1.0,
    ρh = 1.0,
    Kh = 1.75,
    nh = 2,
    fBox = 1.0,
    D = 0.0,
    fg = 0.0,
    xMax = 20.0,
    yMax = 20.0,
    zMax = 20.0,
)

# Define Agent and Rules
agent = UnstructuredMesh(
    3, # number of spatial dimensions of the model

    # parameters of the agent (including id, x, y, z, already defined by default)
    propertiesNode = (
        # Polarities
        px = Float64,
        py = Float64,
        pz = Float64,
        ρ = Float64,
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
    rMax = max(p.r, p.KB, p.Kh)

    for i1 in 1:length(u.n.x)

        # Neighbors
        du.n.x[i1] = 0.0
        du.n.y[i1] = 0.0
        du.n.z[i1] = 0.0
        u.n.ρ[i1] = 0.0
        for i2 in 1:length(u.n.x)
            
            if i1 == i2
                continue
            end

            x1, y1, z1, x2, y2, z2, r₁₂ = periodicPositionsDistance(
                    u.n.x[i1], u.n.y[i1], u.n.z[i1],
                    u.n.x[i2], u.n.y[i2], u.n.z[i2],
                    (0.0, p.xMax),
                    (0.0, p.yMax),
                    nothing,
                    rMax
                )

            rnx, rny, rnz = normalizeVector3D(
                x1 - x2, y1 - y2, z1 - z2
            )

            if r₁₂ > p.KB
                continue
            end

            # Sphere interaction
            fr = B(
                r₁₂, p.fA, p.r, p.nR
            )

            du.n.x[i1] += fr*rnx
            du.n.y[i1] += fr*rny
            du.n.z[i1] += fr*rnz
            du.n.x[i2] -= fr*rnx
            du.n.y[i2] -= fr*rny
            du.n.z[i2] -= fr*rnz

            # Anisotropic interaction - Polar alignment
            fxₐ, fyₐ, fzₐ, fpxₐ, fpyₐ, fpzₐ = dAnisotropicInteraction(
                x1, y1, z1, u.n.px[i1], u.n.py[i1], u.n.pz[i1],
                x2, y2, z2, u.n.px[i2], u.n.py[i2], u.n.pz[i2],
                p.a, p.b, p.c, p.fB, p.KB, p.nB, p.α
            )

            du.n.x[i1] += fxₐ
            du.n.y[i1] += fyₐ
            du.n.z[i1] += fzₐ
            du.n.px[i1] += fpxₐ 
            du.n.py[i1] += fpyₐ 
            du.n.pz[i1] += fpzₐ

            # Multibody hydrophobic interaction
            u.n.ρ[i1] += B(
                r₁₂, p.ρh, p.Kh, p.nh
            )

        end

        # Gravity force
        du.n.z[i1] -= p.fg

        # Boundary conditions
        # du.n.x[i1] += boundaryForce(u.n.x[i1], 0.0, p.xMax, p.fBox)
        # du.n.y[i1] += boundaryForce(u.n.y[i1], 0.0, p.yMax, p.fBox)
        if u.n.z[i1] < 0.0
            du.n.z[i1] += sigmoid(abs(u.n.z[i1])+1.0, p.fA, 1.0, p.nR)
        else
            du.n.z[i1] += boundaryForce(u.n.z[i1], 0.0, p.zMax, p.fBox)
        end

        # Hydrophobic forces
        dC_ = p.fC * dC(u.n.ρ[i1])
        for i2 in 1:length(u.n.x)

            if i1 == i2
                continue
            end

            x1, y1, z1, x2, y2, z2, r₁₂ = periodicPositionsDistance(
                    u.n.x[i1], u.n.y[i1], u.n.z[i1],
                    u.n.x[i2], u.n.y[i2], u.n.z[i2],
                    (0.0, p.xMax),
                    (0.0, p.yMax),
                    nothing, 
                    rMax
                )

            if r₁₂ > rMax
                continue
            end

            dB_ = dB(r₁₂, p.ρh, p.Kh, p.nh)
            fxₐ, fyₐ, fzₐ = - dC_ .* dB_ .* dR(
                x1, y1, z1,
                x2, y2, z2
            )
            du.n.x[i1] += fxₐ
            du.n.y[i1] += fyₐ
            du.n.z[i1] += fzₐ
            du.n.x[i2] -= fxₐ
            du.n.y[i2] -= fyₐ
            du.n.z[i2] -= fzₐ

        end

    end

end function noise!(du,u,p,t)
    
    for i in 1:length(u.n.x)
        du.n.x[i] = sqrt(2*p[1].D)
        du.n.y[i] = sqrt(2*p[1].D)
        du.n.z[i] = sqrt(2*p[1].D)
    end

end

@addRule model=agent scope=update function updatePolarities!(uNew, u, p, t)
    for i in 1:length(u.n.x)

        # Periodic Conditions
        uNew.n.x[i] = periodic(u.n.x[i], 0.0, p[1].xMax)
        uNew.n.y[i] = periodic(u.n.y[i], 0.0, p[1].yMax)

        m = euclideanDistance3D(0.0, 0.0, 0.0, u.n.px[i], u.n.py[i], u.n.pz[i])
        if !(m ≈ 1.)
            # Normalize polarization
            px, py, pz = normalizeVector3D(u.n.px[i], u.n.py[i], u.n.pz[i])
            uNew.n.px[i] = px
            uNew.n.py[i] = py
            uNew.n.pz[i] = pz
        end
    end
end