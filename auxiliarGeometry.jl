@inline function periodic(x::Float64, xMin::Float64, xMax::Float64)
    return xMin + mod(x - xMin, xMax - xMin)
end
periodic(x, xMin, xMax, r) = x < xMin + r ? xMax + (x-xMin) : (x > xMax - r ? xMin - (xMax-x) : x)

@inline function periodicPositionsDistance(
    x1::Float64, y1::Float64, z1::Float64,
    x2::Float64, y2::Float64, z2::Float64,
    xLims, yLims, zLims,
    r::Float64
)
    # --- raw distance ---
    dx  = x2 - x1
    dy  = y2 - y1
    dz  = z2 - z1
    r12 = sqrt(dx*dx + dy*dy + dz*dz)

    # --- test periodic shift for particle 1 ---
    if xLims !== nothing
        x1p = periodic(x1, xLims[1], xLims[2], r)
        y1p = periodic(y1, yLims[1], yLims[2], r)
        z1p = periodic(z1, zLims[1], zLims[2], r)

        dxp = x2 - x1p
        dyp = y2 - y1p
        dzp = z2 - z1p
        r12p1 = sqrt(dxp*dxp + dyp*dyp + dzp*dzp)
    else
        r12p1 = Inf
    end

    # --- test periodic shift for particle 2 ---
    if xLims !== nothing
        x2p = periodic(x2, xLims[1], xLims[2], r)
        y2p = periodic(y2, yLims[1], yLims[2], r)
        z2p = periodic(z2, zLims[1], zLims[2], r)

        dxp = x2p - x1
        dyp = y2p - y1
        dzp = z2p - z1
        r12p2 = sqrt(dxp*dxp + dyp*dyp + dzp*dzp)
    else
        r12p2 = Inf
    end

    # --- choose minimum distance (no argmin allocation) ---
    if r12 ≤ r12p1 && r12 ≤ r12p2
        return x1, y1, z1, x2, y2, z2, r12
    elseif r12p1 ≤ r12p2
        return x1p, y1p, z1p, x2, y2, z2, r12p1
    else
        return x1, y1, z1, x2p, y2p, z2p, r12p2
    end
end

@inline function periodicPositionsDistance!(
    out,
    x1,y1,z1, x2,y2,z2,
    xLims,yLims,zLims,
    r
)
    # raw positions
    dx = x2 - x1
    dy = y2 - y1
    dz = z2 - z1
    r12 = sqrt(dx*dx + dy*dy + dz*dz)

    best_d = r12
    @inbounds begin
        out[1]=x1; out[2]=y1; out[3]=z1
        out[4]=x2; out[5]=y2; out[6]=z2
        out[7]=r12
    end

    # periodic on particle 1
    if xLims !== nothing || yLims !== nothing || zLims !== nothing
        x1p = 0.0; y1p = 0.0; z1p = 0.0
        if xLims !== nothing
            x1p = periodic(x1, xLims[1], xLims[2], r)
        else
            x1p = x1
        end
        if yLims !== nothing
            y1p = periodic(y1, yLims[1], yLims[2], r)
        else
            y1p = y1
        end
        if zLims !== nothing
            z1p = periodic(z1, zLims[1], zLims[2], r)
        else
            z1p = z1
        end

        dxp = x2 - x1p
        dyp = y2 - y1p
        dzp = z2 - z1p
        d = sqrt(dxp*dxp + dyp*dyp + dzp*dzp)

        if d < best_d
            @inbounds begin
                out[1] = x1p; out[2] = y1p; out[3] = z1p
                out[4] = x2;  out[5] = y2;  out[6] = z2
                out[7] = d
            end
            best_d = d
        end
    end

    # periodic on particle 2
    if xLims !== nothing || yLims !== nothing || zLims !== nothing
        x2p = 0.0; y2p = 0.0; z2p = 0.0
        if xLims !== nothing
            x2p = periodic(x2, xLims[1], xLims[2], r)
        else
            x2p = x2
        end
        if yLims !== nothing
            y2p = periodic(y2, yLims[1], yLims[2], r)
        else
            y2p = y2
        end
        if zLims !== nothing
            z2p = periodic(z2, zLims[1], zLims[2], r)
        else
            z2p = z2
        end

        dxp = x2p - x1
        dyp = y2p - y1
        dzp = z2p - z1
        d = sqrt(dxp*dxp + dyp*dyp + dzp*dzp)

        if d < best_d
            @inbounds begin
                out[1] = x1;  out[2] = y1;  out[3] = z1
                out[4] = x2p; out[5] = y2p; out[6] = z2p
                out[7] = d
            end
        end
    end

    return out
end
