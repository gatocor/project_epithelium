using GLMakie
using ColorTypes: RGBA
GLMakie.activate!(; visible=false)

function to_vecs(θ, ϕ)
    vx = cos.(ϕ) .* sin.(θ)
    vy = sin.(ϕ) .* sin.(θ)
    vz = cos.(θ)
    return vx, vy, vz
end

function plotPolarCells(
        com, parameters; 
        filename="polar_cells.png", 
        size=(800, 800), azimuth=0, elevation=45, 
        color=(:lightblue, 0.10), plane_z=nothing, plane_size=nothing, 
        fig=nothing, ax=nothing, 
        cmin=nothing, cmax=nothing, colormap=:viridis, alpha=1.0
    )

    if color in keys(com.n._p)
        color = com.n[color]
        
    end

    if ax === nothing
        fig = Figure(size=size, backgroundcolor = :black)
        ax = Axis3(fig[1, 1], aspect=:data, azimuth=azimuth, elevation=elevation)
    end
    x, y, z  = com.n.x, com.n.y, com.n.z
    vx, vy, vz = com.n.px/2, com.n.py/2, com.n.pz/2
    
    # Handle color array with optional cmin/cmax
    if color isa AbstractArray && length(color) == length(x)
        colorrange = (
            cmin === nothing ? minimum(color) : cmin,
            cmax === nothing ? maximum(color) : cmax
        )
        plt = meshscatter!(ax, x, y, z; markersize = parameters.r[1], color = color, colormap = colormap, colorrange = colorrange, alpha = alpha)
        # Add colorbar
        Colorbar(fig[1, 2], plt; labelcolor=:white, tickcolor=:white, ticklabelcolor=:white)
    else
        meshscatter!(ax, x, y, z; markersize = parameters.r[1], color = color, alpha = alpha)
    end
    arrows3d!(ax, x, y, z, vx.*1.5, vy.*1.5, vz.*1.5; color = :red)

    if plane_z !== nothing && plane_size !== nothing
        plotPlane(ax, plane_z, plane_size; color=:white)
    end

    save(filename, fig)

    return fig, ax

end

function plotPlane(ax, plane_z, plane_size; color=:white, thickness=0.5)
    # Create a 3D slab (box) so it's visible from the side
    n = 10
    x = range(-plane_size, plane_size, length=n)
    y = range(-plane_size, plane_size, length=n)
    
    z_top = Float32(plane_z)
    z_bottom = Float32(plane_z - thickness)
    
    X, Y = [xi for xi in x, yi in y], [yi for xi in x, yi in y]
    
    color_matrix = fill(RGBA(1.0f0, 1.0f0, 1.0f0, 0.3f0), (n, n))
    
    # Top surface
    Z_top = fill(z_top, size(X))
    surface!(ax, X, Y, Z_top, color=color_matrix)
    
    # Bottom surface
    Z_bottom = fill(z_bottom, size(X))
    surface!(ax, X, Y, Z_bottom, color=color_matrix)
    
    # Side surfaces (4 edges)
    z_edge = range(z_bottom, z_top, length=n)
    
    # Front side (y = -plane_size)
    X_front = [xi for xi in x, zi in z_edge]
    Z_front = [zi for xi in x, zi in z_edge]
    Y_front = fill(Float32(-plane_size), size(X_front))
    color_side = fill(RGBA(0.8f0, 0.8f0, 0.8f0, 0.3f0), size(X_front))
    surface!(ax, X_front, Y_front, Z_front, color=color_side)
    
    # Back side (y = +plane_size)
    Y_back = fill(Float32(plane_size), size(X_front))
    surface!(ax, X_front, Y_back, Z_front, color=color_side)
    
    # Left side (x = -plane_size)
    Y_left = [yi for yi in y, zi in z_edge]
    Z_left = [zi for yi in y, zi in z_edge]
    X_left = fill(Float32(-plane_size), size(Y_left))
    surface!(ax, X_left, Y_left, Z_left, color=color_side)
    
    # Right side (x = +plane_size)
    X_right = fill(Float32(plane_size), size(Y_left))
    surface!(ax, X_right, Y_left, Z_left, color=color_side)
end

function videoPolarCells!(integrator, parameters; dtRecord=0.1, filename="polar_cells.gif", size=(800, 800), azimuth=0, elevation=45, steps=150)
    
    dt = integrator.dt
    nStepsRecord = Int(round(dtRecord/dt))
    steps = steps ÷ nStepsRecord
    
    figure = Figure(size=size, backgroundcolor = :black)
    ax = Axis3(figure[1, 1], aspect=:data, azimuth=azimuth, elevation=elevation)
    x, y, z  = integrator.u.n.x, integrator.u.n.y, integrator.u.n.z
    vx, vy, vz = integrator.u.n.px, integrator.u.n.py, integrator.u.n.pz
    obsx  = Observable(x)
    obsy  = Observable(y)
    obsz  = Observable(z)
    obsvx = Observable(vx)
    obsvy = Observable(vy)
    obsvz = Observable(vz)

    meshscatter!(ax, obsx, obsy, obsz; markersize = parameters.r[1], color = (:lightblue, 0.10))
    arrows3d!(ax, obsx, obsy, obsz, obsvx, obsvy, obsvz; color = :red)

    Makie.record(figure, filename, 1:steps; framerate = 20) do step_num
        # advance your simulation by 1 step (or more, if you prefer)
        for i in 1:nStepsRecord
            step!(integrator)
        end
        println("Recording step ", step_num*nStepsRecord, "/", steps*nStepsRecord)
        com = integrator.u
        
        # update data
        obsx[]  = com.n.x
        obsy[]  = com.n.y
        obsz[]  = com.n.z
        vx, vy, vz = com.n.px, com.n.py, com.n.pz
        obsvx[] = vx
        obsvy[] = vy
        obsvz[] = vz
        # dirs[] = to_vecs(com.θ, com.ϕ)
        reset_limits!(ax)
    end

end

function make_gif_from_frames(dirpath, gif_path; fps=10, gifDuration=10)

    png_files = sort(filter(f -> endswith(f, ".png"), readdir(dirpath)), by=f -> parse(Int, match(r"t(\d+)", f).captures[1]))
        
    if !isempty(png_files)
        # Calculate fps based on desired GIF duration
        n_frames = length(png_files)
        fps = max(1, round(Int, n_frames / gifDuration))
        
        # Create a file list for ffmpeg (ensures correct order)
        listfile = joinpath(dirpath, "filelist.txt")
        open(listfile, "w") do io
            for f in png_files
                println(io, "file '", f, "'")
                println(io, "duration ", gifDuration / n_frames)
            end
        end
        
        # Use ffmpeg with concat demuxer to preserve order
        ffmpeg_cmd = `ffmpeg -y -f concat -safe 0 -i $listfile -vf "fps=$fps,scale=trunc(iw/2)*2:trunc(ih/2)*2" $gif_path`
        run(ffmpeg_cmd)
        rm(listfile)  # Clean up
        
        println("GIF saved to: ", gif_path, " (", n_frames, " frames, ", fps, " fps, ", gifDuration, "s duration)")
    end
end