# %% Activate project and packages
include("auxiliarAlgebra.jl")
include("auxiliarGeometry.jl")
include("forcesNissen2018Modified_v1.jl")

parametersBase = (
    f = 1.0,
    β = 5,
    λ1 = 1.,
    λ2 = .0,
    λ3 = .0,
    γ = 1.0,
    γp = 1.0,
    γq = 1.0,
    r = 1.0,
    dMax = 2.5,
    D = 0.01,
    Dp = 0.01,
    Dq = 0.01,
    fρ = 0.1,
    ρ0 = 6.0,
    Kρ = 2.5,
    nρ = 10,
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
        ρ = Float64,
    ),
)

@addSDE model=agent scope=mechanics function mechanics!(du,u,p,t)    
    
    p = p[1]

    fMax = 0.0; fρMax = 0.0
    for i1 in 1:length(u.n.x)

        # Neighbors
        du.n.x[i1] = du.n.y[i1] = du.n.z[i1] = 0.0
        du.n.px[i1] = du.n.py[i1] = du.n.pz[i1] = 0.0
        du.n.qx[i1] = du.n.qy[i1] = du.n.qz[i1] = 0.0
        u.n.ρ[i1] = 0.0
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
            fMax = max(fMax, abs(f.x1), abs(f.y1), abs(f.z1))

            du.n.x[i1] -= p.γ * f.x1
            du.n.y[i1] -= p.γ * f.y1
            du.n.z[i1] -= p.γ * f.z1
            du.n.px[i1] -= p.γp * f.px1
            du.n.py[i1] -= p.γp * f.py1
            du.n.pz[i1] -= p.γp * f.pz1
            du.n.qx[i1] -= p.γq * f.qx1
            du.n.qy[i1] -= p.γq * f.qy1
            du.n.qz[i1] -= p.γq * f.qz1

            du.n.x[i2] -= p.γ * f.x2
            du.n.y[i2] -= p.γ * f.y2
            du.n.z[i2] -= p.γ * f.z2
            du.n.px[i2] -= p.γp * f.px2
            du.n.py[i2] -= p.γp * f.py2
            du.n.pz[i2] -= p.γp * f.pz2
            du.n.qx[i2] -= p.γq * f.qx2
            du.n.qy[i2] -= p.γq * f.qy2
            du.n.qz[i2] -= p.γq * f.qz2

            # Multibody hydrophobic interaction
            u.n.ρ[i1] += sigmoid(
                r₁₂, 1.0, p.Kρ, p.nρ
            )

        end

        dHydro_ = p.fρ * dQuadratic(u.n.ρ[i1], p.ρ0)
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

            dSigmoid_ = dSigmoid(r₁₂, 1.0, p.Kρ, p.nρ)
            fxₐ, fyₐ, fzₐ = - dHydro_ .* dSigmoid_ .* dR(
                x1, y1, z1,
                x2, y2, z2
            )
            fρMax = max(fρMax, abs(fxₐ), abs(fyₐ), abs(fzₐ))
            du.n.x[i1] += fxₐ
            du.n.y[i1] += fyₐ
            du.n.z[i1] += fzₐ
            du.n.x[i2] -= fxₐ
            du.n.y[i2] -= fyₐ
            du.n.z[i2] -= fzₐ

        end

    end

    println("Max force: ", fMax, " | Max hydro force: ", fρMax, " | Max ρ: ", maximum(u.n.ρ))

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