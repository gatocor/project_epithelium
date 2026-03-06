using Distributions
using Random
using LinearAlgebra

function randDisk3D(N, radius; center=(0.,0.), orientation=[0.,0.,1.],  zRandom=(-1.,1.), seed=0)

    Random.seed!(seed) # For reproducibility

    n = 0

    x = []; y=[]
    while n < N

        x0 = rand(Uniform(0,radius))
        y0 = rand(Uniform(0,radius))

        if (x0^2+y0^2) < radius

            push!(x, x0)
            push!(y, y0)

            n += 1
            
        end

    end

    z = rand(Uniform(zRandom...), N)

    # Get rotation matrix
    R = rotationMatrix3D2normals(orientation, [0.0, 0.0, 1.0])
    x, y, z = affineTransformation(x, y, z, R, center)

    return N, x, y, z

end

function randSphere3D(N, radius; center=(0.,0.,0.), seed=0)

    Random.seed!(seed) # For reproducibility


    # Keep only points within sphere
    x2 = []; y2 = []; z2 = []
    n = 0
    while n < N
        x = rand(Uniform(-radius,radius))
        y = rand(Uniform(-radius,radius))
        z = rand(Uniform(-radius,radius))

        if (x^2 + y^2 + z^2) < radius^2

            push!(x2, x)
            push!(y2, y)
            push!(z2, z)

            n += 1

        end

    end

    return N, x2, y2, z2

end

function randSphereSurface3D(N, radius; center=(0.,0.,0.), noise=(-1.,1.), seed=0, diameter=1.0, maxiter=100000)

    Random.seed!(seed) # For reproducibility

    x = Float64[]
    y = Float64[]
    z = Float64[]
    
    iter = 0
    while length(x) < N && iter < maxiter
        # Generate random point on sphere surface
        px = randn()
        py = randn()
        pz = randn()
        norm = sqrt(px^2 + py^2 + pz^2)
        px, py, pz = px/norm, py/norm, pz/norm
        
        r = rand(Uniform((radius .+ noise)...))
        x_new = px * r + center[1]
        y_new = py * r + center[2]
        z_new = pz * r + center[3]
        
        # Check if point is valid (not within diameter distance of any existing point)
        valid = true
        for i in 1:length(x)
            dist = sqrt((x_new - x[i])^2 + (y_new - y[i])^2 + (z_new - z[i])^2)
            if dist < diameter
                valid = false
                break
            end
        end
        
        if valid
            push!(x, x_new)
            push!(y, y_new)
            push!(z, z_new)
        end
        
        iter += 1
    end
    
    if length(x) < N
        @warn "Could not place all $N points with minimum distance $diameter after $maxiter iterations. Only placed $(length(x)) points."
    end

    return length(x), x, y, z

end

function randCylinderSurface3D(N, radius, height; center=(0.,0.,0.), noise=(-1.,1.), seed=0, diameter=1.0, maxiter=100000)

    Random.seed!(seed) # For reproducibility

    x = Float64[]
    y = Float64[]
    z = Float64[]
    
    iter = 0
    while length(x) < N && iter < maxiter
        # Generate random point on cylinder surface
        θ = rand(Uniform(0, 2π))
        z_pos = rand(Uniform(-height/2, height/2))
        
        r = radius + rand(Uniform(noise...))
        x_new = r * cos(θ) + center[1]
        y_new = r * sin(θ) + center[2]
        z_new = z_pos + center[3]
        
        # Check if point is valid (not within diameter distance of any existing point)
        valid = true
        for i in 1:length(x)
            dist = sqrt((x_new - x[i])^2 + (y_new - y[i])^2 + (z_new - z[i])^2)
            if dist < diameter
                valid = false
                break
            end
        end
        
        if valid
            push!(x, x_new)
            push!(y, y_new)
            push!(z, z_new)
        end
        
        iter += 1
    end
    
    if length(x) < N
        @warn "Could not place all $N points with minimum distance $diameter after $maxiter iterations. Only placed $(length(x)) points."
    end

    return length(x), x, y, z

end

function randZPlane3D(N, width, height; center=(0.,0.,0.), noise=0., seed=0, diameter=1.0, maxiter=100000)
    
    Random.seed!(seed) # For reproducibility

    x = Float64[]
    y = Float64[]
    z = Float64[]
    
    iter = 0
    while length(x) < N && iter < maxiter
        # Generate random point on plane (before rotation)
        x_local = rand(Uniform(-width/2, width/2))
        y_local = rand(Uniform(-height/2, height/2))
        z_local = noise > 0 ? rand(Uniform(-noise, noise)) : 0.0
        
        # Apply rotation and translation
        x_new = x_local + center[1]
        y_new = y_local + center[2]
        z_new = z_local + center[3]
        
        # Check if point is valid (not within diameter distance of any existing point)
        valid = true
        for i in 1:length(x)
            dist = sqrt((x_new - x[i])^2 + (y_new - y[i])^2 + (z_new - z[i])^2)
            if dist < diameter
                valid = false
                break
            end
        end
        
        if valid
            push!(x, x_new)
            push!(y, y_new)
            push!(z, z_new)
        end
        
        iter += 1
    end
    
    if length(x) < N
        @warn "Could not place all $N points with minimum distance $diameter after $maxiter iterations. Only placed $(length(x)) points."
    end

    return length(x), x, y, z

end

function cubicPackaging2D(radius, curvature; center=(0.,0.), noise=(-0.00001,0.00001), spacing=1.0, seed=0)

    Random.seed!(seed) # For reproducibility

    x = []; y = []
    for i in -Int(radius):0.65:Int(radius)
        for j in -Int(radius):0.65:Int(radius)
            if sqrt((i*spacing)^2 + (j*spacing)^2) < radius
                push!(x, i*spacing + center[1] + rand(Uniform(noise...)))
                push!(y, j*spacing + center[2] + rand(Uniform(noise...)))
            end
        end

    end

    N = length(x)

    # Snap to grid
    z = -curvature .* (x.^2 + y.^2)

    return N, x, y, z

end

function randBox(N; boxsize=(1.,1.,1.), r=1.0, seed=0, maxiter=10000)

    Random.seed!(seed) # For reproducibility

    x = Float64[]
    y = Float64[]
    z = Float64[]
    
    iter = 0
    while length(x) < N && iter < maxiter
        # Sample a new point
        x_new = rand(Uniform(0., boxsize[1]))
        y_new = rand(Uniform(0., boxsize[2]))
        z_new = rand(Uniform(0., boxsize[3]))
        
        # Check if point is valid (not within distance r of any existing point)
        valid = true
        for i in 1:length(x)
            dist = sqrt((x_new - x[i])^2 + (y_new - y[i])^2 + (z_new - z[i])^2)
            if dist <= r
                valid = false
                break
            end
        end
        
        if valid
            push!(x, x_new)
            push!(y, y_new)
            push!(z, z_new)
        end
        
        iter += 1
    end
    
    if length(x) < N
        @warn "Could not place all $N points with minimum distance $r after $maxiter iterations. Only placed $(length(x)) points."
    end

    return length(x), x, y, z

end

function hexagonalDisk(diskRadius; cellRadius=1., center=(0.,0.,0.), zNoise=(-0.1,0.1), seed=0, zPush=0)
    """
    Create a hexagonal packing of cells within a disk.
    
    Parameters:
    - diskRadius: radius of the disk containing the cells
    - cellRadius: radius of individual cells (determines spacing)
    - center: center of the disk (x,y,z)
    - zNoise: noise range in z direction (min, max)
    - seed: random seed for reproducibility
    
    Returns: N, x, y, z arrays
    """
    
    Random.seed!(seed)
    
    # Hexagonal lattice parameters
    # Distance between nearest neighbors in hexagonal packing
    dx = 2.0 * cellRadius  # horizontal spacing
    dy = sqrt(3) * cellRadius  # vertical spacing between rows
    
    x = Float64[]
    y = Float64[]
    
    # Generate hexagonal lattice
    row = 0
    while true
        y_pos = row * dy
        
        # Check if we've gone beyond the disk radius
        if y_pos > diskRadius
            break
        end
        
        # For even rows: start at x=0, for odd rows: offset by dx/2
        x_offset = (row % 2) * (dx / 2)
        
        # Generate points in current row
        col = 0
        while true
            x_pos = col * dx + x_offset
            
            # Check if point is within disk radius
            r = sqrt(x_pos^2 + y_pos^2)
            if r > diskRadius
                break
            end
            
            # Add the point
            push!(x, x_pos + center[1])
            push!(y, y_pos + center[2])
            
            # Also add symmetric points (if not at origin)
            if x_pos != 0
                push!(x, -x_pos + center[1])
                push!(y, y_pos + center[2])
            end
            if y_pos != 0
                push!(x, x_pos + center[1])
                push!(y, -y_pos + center[2])
                
                if x_pos != 0
                    push!(x, -x_pos + center[1])
                    push!(y, -y_pos + center[2])
                end
            end
            
            col += 1
        end
        
        row += 1
    end
    
    # Remove duplicates and points outside disk
    unique_points = Set{Tuple{Float64, Float64}}()
    x_final = Float64[]
    y_final = Float64[]
    
    for i in 1:length(x)
        point = (round(x[i], digits=10), round(y[i], digits=10))
        r = sqrt((x[i] - center[1])^2 + (y[i] - center[2])^2)
        
        if r <= diskRadius && !(point in unique_points)
            push!(unique_points, point)
            push!(x_final, x[i])
            push!(y_final, y[i])
        end
    end
    
    N = length(x_final)
    
    # Add z coordinates with noise
    if zNoise == (0.0, 0.0)
        z_final = [center[3]+zPush*sqrt(diskRadius^2-(x_final[i]^2 + y_final[i]^2)) for i in 1:N]
    else
        z_final = [center[3]+zPush*sqrt(diskRadius^2-(x_final[i]^2 + y_final[i]^2)) + rand(Uniform(zNoise...)) for i in 1:N]
    end

    return N, x_final, y_final, z_final
end

function polarityRandom(N; seed=0)
    Random.seed!(seed)
    return [@normalize(i,j,k) for (i,j,k) in zip(randn(N), randn(N), randn(N))]
end

function polarityZ(N; seed=0)
    Random.seed!(seed)
    return [@normalize(i,j,k) for (i,j,k) in zip(randn(N), randn(N), ones(N))]
end

function polarityRadial(x, y, z; seed=0)
    Random.seed!(seed)
    p = [@normalize(i,j,k) for (i,j,k) in zip(x, y, z)]
    p[x .== 0 .&& y .== 0 .&& z .== 0] .= [(0.0, 0.0, 1.0)]
    return p
end