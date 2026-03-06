function evolve(modelName, parameters, ic, stepsSimulation; 
        integrator_alg=EM(),
        video_name="video.gif", make_gif=true, gifDuration=10.0, 
        imgSize=(800, 600), azimuth=30, elevation=30, 
        color=:viridis, plane_z=0.0, plane_size=100.0, 
        verbose=true,
        NPrint=10, NPlot=10,
        cmin=nothing, cmax=nothing, colormap=:viridis, alpha=1.0,
    )
    
    params = parameters[1]

    mkpath("results/")
    mkpath(string("results/", modelName, "/"))
    mkpath(string("results/", modelName, "/t/"))
    mkpath(string("results/", modelName, "/test/"))

    # Clear path
    dirpath = joinpath("results", modelName, "t")
    files = filter(entry -> isfile(joinpath(dirpath, entry)), readdir(dirpath))
    for f in files
        rm(joinpath(dirpath, f))
    end

    # Save parameters
    json_path = joinpath("results", modelName, "parameters.json")
    open(json_path, "w") do io
        JSON.print(io, parameters, 4)  # 4-space indentation for pretty printing
    end

    # Initialize
    com = createObject(
            agent, 
            n=length(ic.x), 
            neighbors=NeighborsCellLinked(
                cellSize=6*params.r,
                box = [-params.Lx/2 params.Lx/2; -params.Ly/2 params.Ly/2; -params.Lz/2 params.Lz/2],
                # periodic=true
            )
        )
    com.n.x .= ic.x
    com.n.y .= ic.y
    com.n.z .= ic.z
    com.n.px .= ic.px
    com.n.py .= ic.py
    com.n.pz .= ic.pz

    if verbose
        println("Initialized ", length(com.n.x), " cells.")
    end

    com_gpu = toBackend(com, backend)
    problem = CBProblem(agent, com_gpu, (0., 1.), parameters)
    integrator = init(problem, dt=params.dt, mechanics=integrator_alg)
        
    if verbose
        println("Starting integration: ")
    end
            
    idx = lpad(string(0), length(string(stepsSimulation)), '0')
    step!(integrator)
    plotPolarCells(
        toBackend(integrator.u, CPU()), parameters[1]; 
        filename=string("results/",modelName,"/t/t", idx, ".png"), 
        size=imgSize, azimuth=azimuth, elevation=elevation, 
        color=color, plane_z=plane_z, plane_size=plane_size,
        cmin=cmin, cmax=cmax, colormap=colormap, alpha=alpha
    )
    t_initial = time()
    t_last = t_initial
    for i in 1:stepsSimulation

        step!(integrator)
        if i % NPrint == 0
            t_global = time()
            t = t_global - t_last
            if verbose
                print("\n Simulation step ", i, "/", stepsSimulation, " - total time: ", round(t_global - t_initial, digits=2), " s - time/", NPrint," steps: ", round(t, digits=4), " s ")
            end
            t_last = t_global
        end

        if i % NPlot == 0
            idx = lpad(string(i), length(string(stepsSimulation)), '0')
            t=@elapsed plotPolarCells(
                toBackend(integrator.u, CPU()), parameters[1]; 
                filename=string("results/",modelName,"/t/t", idx, ".png"), 
                size=imgSize, azimuth=azimuth, elevation=elevation, 
                color=color, plane_z=plane_z, plane_size=plane_size,
                cmin=cmin, cmax=cmax, colormap=colormap, alpha=alpha
            )
            if verbose
                print("- time plotting: ", round(t, digits=2), " s")
            end
        end

    end
            
    # Create GIF from snapshots
    if make_gif
        println("Creating GIF from snapshots...")
        dirpath = joinpath("results", modelName, "t")
        gif_path = joinpath("results", modelName, video_name)
        make_gif_from_frames(dirpath, gif_path; fps=10, gifDuration=gifDuration)
    end

    return toBackend(integrator.u, CPU())

end