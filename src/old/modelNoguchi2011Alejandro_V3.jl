# using Pkg
# Pkg.activate(".")

using Symbolics
using StaticArrays

include("auxiliar.jl")
include("auxiliarAlgebra.jl")
include("auxiliarGeometry.jl")
include("auxiliarSymbolics.jl")

#############################################################################################################################################################

parametersBase = @parameters begin

    r = 0.5

    D_t = 1.0E-2
    D_r = 0.0E-1
    project_noise = 0.0              # 0.0 = no projection, 1.0 = full projection
    σ = 1.0                          #Rep diameter
    ε_rep = 4.0                          #Rep and Att strength
    ε_attr = 40.0                          #Rep and Att strength
    rho_star = 6.0

    #Rep
    rep_scut = 1.2
    rep_n = 12                           #Cutoff exponent
    rep_a = 1
    rep_B = 0.126

    #Attr
    attr_n = 12                          #Cutoff exponent
    attr_shalf = 1.8 #original 1.8
    attr_scut = attr_shalf + 0.3
    attr_a = log(2.0) * ((attr_scut / attr_shalf) ^ attr_n - 1.0)
    # constant C so U_att = 0 at rho = 0 (Eq. 5)
    C_att = 0.0#0.25 * log(1.0 + exp(4.0 * rho_star))
    attr_neff = 1.0
    
    # w_cv parameters (Eq. 9)
    wcv_n = 12
    r_cc = 3.0 * σ
    r_ga = 0.5 * r_cc

    # Overall interaction cutoff (skip pairs beyond this distance)
    r_cut = max(attr_scut * σ, r_cc)

    # Spin model curvature parameters (Eq. 10)
    k_tilt = 1.0E0      # tilt strength
    k_bend = 1.0E-4      # bend strength

    Cbd = 0.0         # controls spontaneous curvature (0 = symmetric)
    # Anisotropy factor for density metric (ellipsoid flatter along u)
    density_gamma = 0.3  # 0 < density_gamma <= 1; smaller = flatter along u

    # Overdamped dynamics
    zeta_t = 1.0E0       # translational friction
    zeta_r = 1.0E-1       # rotational "friction"

    attr_p = false

end

println("attr_a: ", attr_a)
println("attr_C: ", C_att)
println("attr_scut: ", attr_scut)

dt = 1.0E-5#*parametersBase.σ/parametersBase.D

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

        x1, y1, z1 = u.n.x[i1], u.n.y[i1], u.n.z[i1]
        px1, py1, pz1 = u.n.px[i1], u.n.py[i1], u.n.pz[i1]

        p1 = sqrt(px1^2 + py1^2 + pz1^2)
        px1 = px1 / p1; py1 = py1 / p1; pz1 = pz1 / p1
        
        # Get densities
        for i2 in i1+1:length(u.n.x)
            
            x2, y2, z2 = u.n.x[i2], u.n.y[i2], u.n.z[i2]
            px2, py2, pz2 = u.n.px[i2], u.n.py[i2], u.n.pz[i2]

            p2 = sqrt(px2^2 + py2^2 + pz2^2)
            px2 = px2 / p2; py2 = py2 / p2; pz2 = pz2 / p2

            r12x = x2 - x1; r12y = y2 - y1; r12z = z2 - z1
            r12 = sqrt(r12x^2 + r12y^2 + r12z^2)

            # Anisotropy for i1
            r12_p1_par = r12x * px1 + r12y * py1 + r12z * pz1

            r12_p1_perx = r12x - r12_p1_par * px1
            r12_p1_pery = r12y - r12_p1_par * py1
            r12_p1_perz = r12z - r12_p1_par * pz1
            r12_p1_per_sq = r12_p1_perx^2 + r12_p1_pery^2 + r12_p1_perz^2

            d1 = sqrt(r12_p1_per_sq + (r12_p1_par / p.density_gamma)^2)
            s1 = d1 / p.σ

            # if s1 < p.attr_scut
            #     u.n.ρ[i1] += exp( p.attr_a * (1.0 + 1.0 / ( ( s1 / p.attr_scut ) ^ p.attr_n - 1.0)) )
            # end

            # Anisotropy for i2

            r12_p2_par = r12x * px2 + r12y * py2 + r12z * pz2

            r12_p2_perx = r12x - r12_p2_par * px2
            r12_p2_pery = r12y - r12_p2_par * py2
            r12_p2_perz = r12z - r12_p2_par * pz2
            r12_p2_per_sq = r12_p2_perx^2 + r12_p2_pery^2 + r12_p2_perz^2

            d2 = sqrt(r12_p2_per_sq + (r12_p2_par / p.density_gamma)^2)

            s2 = d2 / p.σ

            # if s2 < p.attr_scut
            #     u.n.ρ[i2] += exp( p.attr_a * (1.0 + 1.0 / ( ( s2 / p.attr_scut ) ^ p.attr_n - 1.0)) )
            # end

            if max(s1, s2) < p.attr_scut
                ρ = exp( p.attr_a * (1.0 + 1.0 / ( ( s1 / p.attr_scut ) ^ p.attr_n - 1.0)) ) * exp( p.attr_a * (1.0 + 1.0 / ( ( s2 / p.attr_scut ) ^ p.attr_n - 1.0)) )
                u.n.ρ[i1] += ρ^p.attr_neff
                u.n.ρ[i2] += ρ^p.attr_neff
            end

        end

        # Get forces
        for i2 in 1:length(u.n.x)

            if i1 == i2
                continue
            end

            x2, y2, z2 = u.n.x[i2], u.n.y[i2], u.n.z[i2]
            px2, py2, pz2 = u.n.px[i2], u.n.py[i2], u.n.pz[i2]

            p2 = sqrt(px2^2 + py2^2 + pz2^2)
            px2 = px2 / p2; py2 = py2 / p2; pz2 = pz2 / p2

            r12x = x2 - x1; r12y = y2 - y1; r12z = z2 - z1
            r12 = sqrt(r12x^2 + r12y^2 + r12z^2)

            if r12 > p.r_cut
                continue
            end

            r12x_n = r12x / r12; r12y_n = r12y / r12; r12z_n = r12z / r12

            dr12_dx = r12x_n
            dr12_dy = r12y_n
            dr12_dz = r12z_n

            s12 = r12 / p.σ

            ## Repulsive force
            if s12 < p.rep_scut
                frep = exp( p.rep_a * ( 1.0 + 1.0 / ( ( s12 / p.rep_scut ) ^ p.rep_n - 1.0 ) ) )
                dfrep_dr12 = - frep * p.rep_a * p.rep_n * s12^(p.rep_n - 1.0) / ( p.σ * ( ( s12 / p.rep_scut ) ^ p.rep_n - 1.0 )^2 * p.rep_scut^p.rep_n )

                A = exp( -20.0 * ( s12 - 1.0 ) + p.rep_B )
                dA_dr12 = -20.0 / p.σ * A

                dU_rep_dr = A * dfrep_dr12 + frep * dA_dr12 / 2

                du.n.x[i1] += p.ε_rep * dU_rep_dr * r12x_n / p.zeta_t
                du.n.y[i1] += p.ε_rep * dU_rep_dr * r12y_n / p.zeta_t
                du.n.z[i1] += p.ε_rep * dU_rep_dr * r12z_n / p.zeta_t

                du.n.x[i2] -= p.ε_rep * dU_rep_dr * r12x_n / p.zeta_t
                du.n.y[i2] -= p.ε_rep * dU_rep_dr * r12y_n / p.zeta_t
                du.n.z[i2] -= p.ε_rep * dU_rep_dr * r12z_n / p.zeta_t

            end

            ## Attractive force
            if s12 < p.attr_scut

                # Attractive force p1 * r12
                r12_p1_par = r12x * px1 + r12y * py1 + r12z * pz1

                r12_p1_perx = r12x - r12_p1_par * px1
                r12_p1_pery = r12y - r12_p1_par * py1
                r12_p1_perz = r12z - r12_p1_par * pz1
                
                r12_p1_per_sq = r12_p1_perx^2 + r12_p1_pery^2 + r12_p1_perz^2
                d1 = sqrt(r12_p1_per_sq + (r12_p1_par / p.density_gamma)^2)
                s1 = d1 / p.σ

                # Attractive force p2 * r12
                r12_p2_par = r12x * px2 + r12y * py2 + r12z * pz2

                r12_p2_perx = r12x - r12_p2_par * px2
                r12_p2_pery = r12y - r12_p2_par * py2
                r12_p2_perz = r12z - r12_p2_par * pz2
                
                r12_p2_per_sq = r12_p2_perx^2 + r12_p2_pery^2 + r12_p2_perz^2
                d2 = sqrt(r12_p2_per_sq + (r12_p2_par / p.density_gamma)^2)
                s2 = d2 / p.σ

                if max(s1, s2) < p.attr_scut

                    rho_1 = u.n.ρ[i1]

                    # println(i1, "-", i2)
                    # @autodiffs begin 

                    # Attractive force p1 * r12
                    r12x = x2 - x1
                    r12y = y2 - y1
                    r12z = z2 - z1
                    r12 = sqrt(r12x^2 + r12y^2 + r12z^2)

                    # p1*r12 terms
                    r12_p1_par = r12x * px1 + r12y * py1 + r12z * pz1

                    r12_p1_perx = r12x - r12_p1_par * px1
                    r12_p1_pery = r12y - r12_p1_par * py1
                    r12_p1_perz = r12z - r12_p1_par * pz1
                    
                    r12_p1_per_sq = r12_p1_perx^2 + r12_p1_pery^2 + r12_p1_perz^2
                    d1 = sqrt(r12_p1_per_sq + (r12_p1_par / p.density_gamma)^2)
                    s1 = d1 / p.σ

                    dr12_p1_par_dx1 = - px1
                    dr12_p1_par_dy1 = - py1
                    dr12_p1_par_dz1 = - pz1
                    dr12_p1_par_dx2 = px1
                    dr12_p1_par_dy2 = py1
                    dr12_p1_par_dz2 = pz1
                    dr12_p1_par_dpx1 = r12x
                    dr12_p1_par_dpy1 = r12y
                    dr12_p1_par_dpz1 = r12z
                    dr12_p1_par_dpx2 = 0.0
                    dr12_p1_par_dpy2 = 0.0
                    dr12_p1_par_dpz2 = 0.0

                    dr12_p1_per_sq_dx1 = 2.0 * r12_p1_perx * (-1.0 + px1 * px1) +
                                         2.0 * r12_p1_pery * (px1 * py1) +
                                         2.0 * r12_p1_perz * (px1 * pz1)
                    dr12_p1_per_sq_dy1 = 2.0 * r12_p1_perx * (py1 * px1) +
                                         2.0 * r12_p1_pery * (-1.0 + py1 * py1) +
                                         2.0 * r12_p1_perz * (py1 * pz1)
                    dr12_p1_per_sq_dz1 = 2.0 * r12_p1_perx * ( pz1 * px1) +
                                         2.0 * r12_p1_pery * ( pz1 * py1) +
                                         2.0 * r12_p1_perz * (-1.0 + pz1 * pz1)
                    dr12_p1_per_sq_dx2 = - dr12_p1_per_sq_dx1
                    dr12_p1_per_sq_dy2 = - dr12_p1_per_sq_dy1
                    dr12_p1_per_sq_dz2 = - dr12_p1_per_sq_dz1
                    dr12_p1_per_sq_dpx1 = 2.0 * r12_p1_perx * ( - r12_p1_par - r12x * px1 ) +
                                          2.0 * r12_p1_pery * ( - r12x * py1 ) +
                                          2.0 * r12_p1_perz * ( - r12x * pz1 )
                    dr12_p1_per_sq_dpy1 = 2.0 * r12_p1_perx * ( - r12y * px1 ) +
                                          2.0 * r12_p1_pery * ( - r12_p1_par - r12y * py1 ) +
                                          2.0 * r12_p1_perz * ( - r12y * pz1 )
                    dr12_p1_per_sq_dpz1 = 2.0 * r12_p1_perx * ( - r12z * px1 ) +
                                          2.0 * r12_p1_pery * ( - r12z * py1 ) +
                                          2.0 * r12_p1_perz * ( - r12_p1_par - r12z * pz1 )
                    dr12_p1_per_sq_dpx2 = 0.0
                    dr12_p1_per_sq_dpy2 = 0.0
                    dr12_p1_per_sq_dpz2 = 0.0

                    ds1_dr12_p1_par = (r12_p1_par / p.density_gamma^2) / (p.σ * d1)
                    ds1_dr12_p1_per_sq = (0.5 / (p.σ * d1))

                    fcut1 = exp( p.attr_a * ( 1.0 + 1.0 / ( ( s1 / p.attr_scut ) ^ p.attr_n - 1.0 ) ) )
                    dfcut1_ds1 = - fcut1 * p.attr_a * p.attr_n * s1 ^ ( p.attr_n - 1.0 ) / ( p.σ * ( ( s1 / p.attr_scut ) ^ p.attr_n - 1.0 ) ^ 2 * p.attr_scut ^ p.attr_n )
                    
                    # p2*r12 terms
                    r12_p2_par = r12x * px2 + r12y * py2 + r12z * pz2

                    r12_p2_perx = r12x - r12_p2_par * px2
                    r12_p2_pery = r12y - r12_p2_par * py2
                    r12_p2_perz = r12z - r12_p2_par * pz2

                    r12_p2_per_sq = r12_p2_perx^2 + r12_p2_pery^2 + r12_p2_perz^2
                    d2 = sqrt(r12_p2_per_sq + (r12_p2_par / p.density_gamma)^2)
                    s2 = d2 / p.σ

                    dr12_p2_par_dx1 = - px2
                    dr12_p2_par_dy1 = - py2
                    dr12_p2_par_dz1 = - pz2
                    dr12_p2_par_dx2 = px2
                    dr12_p2_par_dy2 = py2
                    dr12_p2_par_dz2 = pz2
                    dr12_p2_par_dpx1 = 0.0
                    dr12_p2_par_dpy1 = 0.0
                    dr12_p2_par_dpz1 = 0.0
                    dr12_p2_par_dpx2 = r12x
                    dr12_p2_par_dpy2 = r12y
                    dr12_p2_par_dpz2 = r12z

                    dr12_p2_per_sq_dx1 = 2.0 * r12_p2_perx * (-1.0 + px2 * px2) +
                                        2.0 * r12_p2_pery * (px2 * py2) +
                                        2.0 * r12_p2_perz * (px2 * pz2)
                    dr12_p2_per_sq_dy1 = 2.0 * r12_p2_perx * (py2 * px2) +
                                        2.0 * r12_p2_pery * (-1.0 + py2 * py2) +
                                        2.0 * r12_p2_perz * (py2 * pz2)
                    dr12_p2_per_sq_dz1 = 2.0 * r12_p2_perx * (pz2 * px2) +
                                        2.0 * r12_p2_pery * (pz2 * py2) +
                                        2.0 * r12_p2_perz * (-1.0 + pz2 * pz2)
                    dr12_p2_per_sq_dx2 = - dr12_p2_per_sq_dx1
                    dr12_p2_per_sq_dy2 = - dr12_p2_per_sq_dy1
                    dr12_p2_per_sq_dz2 = - dr12_p2_per_sq_dz1
                    dr12_p2_per_sq_dpx1 = 0.0
                    dr12_p2_per_sq_dpy1 = 0.0
                    dr12_p2_per_sq_dpz1 = 0.0
                    dr12_p2_per_sq_dpx2 = 2.0 * r12_p2_perx * ( - r12_p2_par - r12x * px2 ) +
                                        2.0 * r12_p2_pery * ( - r12x * py2 ) +
                                        2.0 * r12_p2_perz * ( - r12x * pz2 )
                    dr12_p2_per_sq_dpy2 = 2.0 * r12_p2_perx * ( - r12y * px2 ) +
                                        2.0 * r12_p2_pery * ( - r12_p2_par - r12y * py2 ) +
                                        2.0 * r12_p2_perz * ( - r12y * pz2 )
                    dr12_p2_per_sq_dpz2 = 2.0 * r12_p2_perx * ( - r12z * px2 ) +
                                        2.0 * r12_p2_pery * ( - r12z * py2 ) +
                                        2.0 * r12_p2_perz * ( - r12_p2_par - r12z * pz2 )

                    ds2_dr12_p2_par = (r12_p2_par / p.density_gamma^2) / (p.σ * d2)
                    ds2_dr12_p2_per_sq = (0.5 / (p.σ * d2))

                    fcut2 = exp( p.attr_a * ( 1.0 + 1.0 / ( ( s2 / p.attr_scut ) ^ p.attr_n - 1.0 ) ) )
                    dfcut2_ds2 = - fcut2 * p.attr_a * p.attr_n * s2 ^ ( p.attr_n - 1.0 ) / ( p.σ * ( ( s2 / p.attr_scut ) ^ p.attr_n - 1.0 ) ^ 2 * p.attr_scut ^ p.attr_n )

                    #rho_1 
                    rhoeff = (fcut1 * fcut2)^p.attr_neff
                    drhoeff_ds1 = p.attr_neff * ( fcut1 * fcut2 )^(p.attr_neff - 1) * fcut2 * dfcut1_ds1
                    drhoeff_ds2 = p.attr_neff * ( fcut1 * fcut2 )^(p.attr_neff - 1) * fcut1 * dfcut2_ds2

                    # U
                    dU_drho_1 = -1.0 / (exp(4.0 * (rho_1 - p.rho_star)) + 1.0)

                    # Derivatives for rho1 terms
                    dx1_ = -p.ε_attr * dU_drho_1 * (
                            drhoeff_ds1 * ( ds1_dr12_p1_par * dr12_p1_par_dx1 + ds1_dr12_p1_per_sq * dr12_p1_per_sq_dx1 ) +
                            drhoeff_ds2 * ( ds2_dr12_p2_par * dr12_p2_par_dx1 + ds2_dr12_p2_per_sq * dr12_p2_per_sq_dx1 )
                        )
                    dy1_ = -p.ε_attr * dU_drho_1 * (
                            drhoeff_ds1 * ( ds1_dr12_p1_par * dr12_p1_par_dy1 + ds1_dr12_p1_per_sq * dr12_p1_per_sq_dy1 ) +
                            drhoeff_ds2 * ( ds2_dr12_p2_par * dr12_p2_par_dy1 + ds2_dr12_p2_per_sq * dr12_p2_per_sq_dy1 )
                        )
                    dz1_ = -p.ε_attr * dU_drho_1 * (
                            drhoeff_ds1 * ( ds1_dr12_p1_par * dr12_p1_par_dz1 + ds1_dr12_p1_per_sq * dr12_p1_per_sq_dz1 ) +
                            drhoeff_ds2 * ( ds2_dr12_p2_par * dr12_p2_par_dz1 + ds2_dr12_p2_per_sq * dr12_p2_per_sq_dz1 )
                        )

                    dpx1_ = -p.ε_attr * dU_drho_1 * (
                            drhoeff_ds1 * ( ds1_dr12_p1_par * dr12_p1_par_dpx1 + ds1_dr12_p1_per_sq * dr12_p1_per_sq_dpx1 ) +
                            drhoeff_ds2 * ( ds2_dr12_p2_par * dr12_p2_par_dpx1 + ds2_dr12_p2_per_sq * dr12_p2_per_sq_dpx1 )
                        )
                    dpy1_ = -p.ε_attr * dU_drho_1 * (
                            drhoeff_ds1 * ( ds1_dr12_p1_par * dr12_p1_par_dpy1 + ds1_dr12_p1_per_sq * dr12_p1_per_sq_dpy1 ) +
                            drhoeff_ds2 * ( ds2_dr12_p2_par * dr12_p2_par_dpy1 + ds2_dr12_p2_per_sq * dr12_p2_per_sq_dpy1 )
                        )
                    dpz1_ = -p.ε_attr * dU_drho_1 * (
                            drhoeff_ds1 * ( ds1_dr12_p1_par * dr12_p1_par_dpz1 + ds1_dr12_p1_per_sq * dr12_p1_per_sq_dpz1 ) +
                            drhoeff_ds2 * ( ds2_dr12_p2_par * dr12_p2_par_dpz1 + ds2_dr12_p2_per_sq * dr12_p2_per_sq_dpz1 )
                        )

                    dx2_ = -p.ε_attr * dU_drho_1 * (
                            drhoeff_ds1 * ( ds1_dr12_p1_par * dr12_p1_par_dx2 + ds1_dr12_p1_per_sq * dr12_p1_per_sq_dx2 ) +
                            drhoeff_ds2 * ( ds2_dr12_p2_par * dr12_p2_par_dx2 + ds2_dr12_p2_per_sq * dr12_p2_per_sq_dx2 )
                        )
                    dy2_ = -p.ε_attr * dU_drho_1 * (
                            drhoeff_ds1 * ( ds1_dr12_p1_par * dr12_p1_par_dy2 + ds1_dr12_p1_per_sq * dr12_p1_per_sq_dy2 ) +
                            drhoeff_ds2 * ( ds2_dr12_p2_par * dr12_p2_par_dy2 + ds2_dr12_p2_per_sq * dr12_p2_per_sq_dy2 )
                        )
                    dz2_ = -p.ε_attr * dU_drho_1 * (
                            drhoeff_ds1 * ( ds1_dr12_p1_par * dr12_p1_par_dz2 + ds1_dr12_p1_per_sq * dr12_p1_per_sq_dz2 ) +
                            drhoeff_ds2 * ( ds2_dr12_p2_par * dr12_p2_par_dz2 + ds2_dr12_p2_per_sq * dr12_p2_per_sq_dz2 )
                        )

                    dpx2_ = -p.ε_attr * dU_drho_1 * (
                            drhoeff_ds1 * ( ds1_dr12_p1_par * dr12_p1_par_dpx2 + ds1_dr12_p1_per_sq * dr12_p1_per_sq_dpx2 ) +
                            drhoeff_ds2 * ( ds2_dr12_p2_par * dr12_p2_par_dpx2 + ds2_dr12_p2_per_sq * dr12_p2_per_sq_dpx2 )
                        )
                    dpy2_ = -p.ε_attr * dU_drho_1 * (
                            drhoeff_ds1 * ( ds1_dr12_p1_par * dr12_p1_par_dpy2 + ds1_dr12_p1_per_sq * dr12_p1_per_sq_dpy2 ) +
                            drhoeff_ds2 * ( ds2_dr12_p2_par * dr12_p2_par_dpy2 + ds2_dr12_p2_per_sq * dr12_p2_per_sq_dpy2 )
                        )
                    dpz2_ = -p.ε_attr * dU_drho_1 * (
                            drhoeff_ds1 * ( ds1_dr12_p1_par * dr12_p1_par_dpz2 + ds1_dr12_p1_per_sq * dr12_p1_per_sq_dpz2 ) +
                            drhoeff_ds2 * ( ds2_dr12_p2_par * dr12_p2_par_dpz2 + ds2_dr12_p2_per_sq * dr12_p2_per_sq_dpz2 )
                        )

                    # U1 = 0.25 * log(1.0 + exp(-4.0 * (rho_1 - p.rho_star)))
                    # end (rho_1, dU_drho_1)
                    # -p.ε_attr * dU_drho_1 * rhoeff
                    # end (x1, dx1_) (y1, dy1_) (z1, dz1_) (px1, dpx1_) (py1, dpy1_) (pz1, dpz1_) (x2, dx2_) (y2, dy2_) (z2, dz2_) (px2, dpx2_) (py2, dpy2_) (pz2, dpz2_)

                    # Update
                    du.n.x[i1] += dx1_ / p.zeta_t
                    du.n.y[i1] += dy1_ / p.zeta_t
                    du.n.z[i1] += dz1_ / p.zeta_t

                    if p.attr_p
                        du.n.px[i1] += dpx1_ / p.zeta_r
                        du.n.py[i1] += dpy1_ / p.zeta_r
                        du.n.pz[i1] += dpz1_ / p.zeta_r
                    end

                    du.n.x[i2] += dx2_ / p.zeta_t
                    du.n.y[i2] += dy2_ / p.zeta_t
                    du.n.z[i2] += dz2_ / p.zeta_t

                    if p.attr_p
                        du.n.px[i2] += dpx2_ / p.zeta_r
                        du.n.py[i2] += dpy2_ / p.zeta_r
                        du.n.pz[i2] += dpz2_ / p.zeta_r
                    end

                end

            end

            # Tilt and Bend forces
            if r12 < p.r_cut

                # @autodiffs begin

                r12x = x2 - x1; r12y = y2 - y1; r12z = z2 - z1
                r12 = sqrt(r12x^2 + r12y^2 + r12z^2)

                r12x_n = r12x / r12; r12y_n = r12y / r12; r12z_n = r12z / r12

                dr12_dx = r12x_n
                dr12_dy = r12y_n
                dr12_dz = r12z_n

                dr12x_n_dr12x = (1.0 - r12x_n * r12x_n) / r12
                dr12x_n_dr12y = -r12x_n * r12y_n / r12
                dr12x_n_dr12z = -r12x_n * r12z_n / r12
                dr12y_n_dr12x = -r12y_n * r12x_n / r12
                dr12y_n_dr12y = (1.0 - r12y_n * r12y_n) / r12
                dr12y_n_dr12z = -r12y_n * r12z_n / r12
                dr12z_n_dr12x = -r12z_n * r12x_n / r12
                dr12z_n_dr12y = -r12z_n * r12y_n / r12
                dr12z_n_dr12z = (1.0 - r12z_n * r12z_n) / r12

                s12 = r12 / p.σ

                #wc
                num = ( r12 / p.r_ga ) ^ 2
                dnum_dr12 = 2.0 * r12 / p.r_ga^2

                den = ( ( r12 / p.r_cc ) ^ p.wcv_n - 1 )
                dden_dr12 = p.wcv_n * ( r12 / p.r_cc ) ^ ( p.wcv_n - 1 ) / ( p.r_cc )

                wcv = exp( num / den )
                dwcv_dr12 = wcv * ( dnum_dr12 * den - num * dden_dr12 ) / den^2

                # U tilt 1
                A1 = px1 * r12x_n + py1 * r12y_n + pz1 * r12z_n
                A1_sq = A1^2

                dA1_sq_dr12x = 2.0 * A1 * ( px1 * dr12x_n_dr12x + py1 * dr12y_n_dr12x + pz1 * dr12z_n_dr12x )
                dA1_sq_dr12y = 2.0 * A1 * ( px1 * dr12x_n_dr12y + py1 * dr12y_n_dr12y + pz1 * dr12z_n_dr12y )
                dA1_sq_dr12z = 2.0 * A1 * ( px1 * dr12x_n_dr12z + py1 * dr12y_n_dr12z + pz1 * dr12z_n_dr12z )
                dA1_sq_dpx1 = 2.0 * A1 * r12x_n
                dA1_sq_dpy1 = 2.0 * A1 * r12y_n
                dA1_sq_dpz1 = 2.0 * A1 * r12z_n

                dx1_tilt1 = - p.k_tilt / 2.0 * ( - dwcv_dr12 * A1_sq * dr12_dx - wcv * dA1_sq_dr12x ) 
                dy1_tilt1 = - p.k_tilt / 2.0 * ( - dwcv_dr12 * A1_sq * dr12_dy - wcv * dA1_sq_dr12y )
                dz1_tilt1 = - p.k_tilt / 2.0 * ( - dwcv_dr12 * A1_sq * dr12_dz - wcv * dA1_sq_dr12z )
                dx2_tilt1 = - p.k_tilt / 2.0 * ( + dwcv_dr12 * A1_sq * dr12_dx + wcv * dA1_sq_dr12x )
                dy2_tilt1 = - p.k_tilt / 2.0 * ( + dwcv_dr12 * A1_sq * dr12_dy + wcv * dA1_sq_dr12y )
                dz2_tilt1 = - p.k_tilt / 2.0 * ( + dwcv_dr12 * A1_sq * dr12_dz + wcv * dA1_sq_dr12z )
                dpx1_tilt1 = - p.k_tilt / 2.0 * wcv * dA1_sq_dpx1
                dpy1_tilt1 = - p.k_tilt / 2.0 * wcv * dA1_sq_dpy1
                dpz1_tilt1 = - p.k_tilt / 2.0 * wcv * dA1_sq_dpz1

                # U tilt 2
                A2 = px2 * r12x_n + py2 * r12y_n + pz2 * r12z_n
                A2_sq = A2^2

                dA2_sq_dr12x = 2.0 * A2 * ( px2 * dr12x_n_dr12x + py2 * dr12y_n_dr12x + pz2 * dr12z_n_dr12x )
                dA2_sq_dr12y = 2.0 * A2 * ( px2 * dr12x_n_dr12y + py2 * dr12y_n_dr12y + pz2 * dr12z_n_dr12y )
                dA2_sq_dr12z = 2.0 * A2 * ( px2 * dr12x_n_dr12z + py2 * dr12y_n_dr12z + pz2 * dr12z_n_dr12z )
                dA2_sq_dpx2 = 2.0 * A2 * r12x_n
                dA2_sq_dpy2 = 2.0 * A2 * r12y_n
                dA2_sq_dpz2 = 2.0 * A2 * r12z_n

                dx1_tilt2 = - p.k_tilt / 2.0 * ( - dwcv_dr12 * A2_sq * dr12_dx - wcv * dA2_sq_dr12x ) 
                dy1_tilt2 = - p.k_tilt / 2.0 * ( - dwcv_dr12 * A2_sq * dr12_dy - wcv * dA2_sq_dr12y )
                dz1_tilt2 = - p.k_tilt / 2.0 * ( - dwcv_dr12 * A2_sq * dr12_dz - wcv * dA2_sq_dr12z )
                dx2_tilt2 = - p.k_tilt / 2.0 * ( + dwcv_dr12 * A2_sq * dr12_dx + wcv * dA2_sq_dr12x )
                dy2_tilt2 = - p.k_tilt / 2.0 * ( + dwcv_dr12 * A2_sq * dr12_dy + wcv * dA2_sq_dr12y )
                dz2_tilt2 = - p.k_tilt / 2.0 * ( + dwcv_dr12 * A2_sq * dr12_dz + wcv * dA2_sq_dr12z )
                dpx2_tilt2 = - p.k_tilt / 2.0 * wcv * dA2_sq_dpx2
                dpy2_tilt2 = - p.k_tilt / 2.0 * wcv * dA2_sq_dpy2
                dpz2_tilt2 = - p.k_tilt / 2.0 * wcv * dA2_sq_dpz2

                # U bend
                B = ( 
                        (px1 - px2 - p.Cbd * r12x_n)^2 +
                        (py1 - py2 - p.Cbd * r12y_n)^2 +
                        (pz1 - pz2 - p.Cbd * r12z_n)^2 
                    )

                dB_dr12x = 2.0 * ( (px1 - px2 - p.Cbd * r12x_n) * ( - p.Cbd * dr12x_n_dr12x ) +
                                   (py1 - py2 - p.Cbd * r12y_n) * ( - p.Cbd * dr12y_n_dr12x ) +
                                   (pz1 - pz2 - p.Cbd * r12z_n) * ( - p.Cbd * dr12z_n_dr12x ) )
                dB_dr12y = 2.0 * ( (px1 - px2 - p.Cbd * r12x_n) * ( - p.Cbd * dr12x_n_dr12y ) +
                                   (py1 - py2 - p.Cbd * r12y_n) * ( - p.Cbd * dr12y_n_dr12y ) +
                                   (pz1 - pz2 - p.Cbd * r12z_n) * ( - p.Cbd * dr12z_n_dr12y ) )
                dB_dr12z = 2.0 * ( (px1 - px2 - p.Cbd * r12x_n) * ( - p.Cbd * dr12x_n_dr12z ) +
                                   (py1 - py2 - p.Cbd * r12y_n) * ( - p.Cbd * dr12y_n_dr12z ) +
                                   (pz1 - pz2 - p.Cbd * r12z_n) * ( - p.Cbd * dr12z_n_dr12z ) )
                dB_dpx1 = 2.0 * (px1 - px2 - p.Cbd * r12x_n)
                dB_dpy1 = 2.0 * (py1 - py2 - p.Cbd * r12y_n)
                dB_dpz1 = 2.0 * (pz1 - pz2 - p.Cbd * r12z_n)
                dB_dpx2 = -2.0 * (px1 - px2 - p.Cbd * r12x_n)
                dB_dpy2 = -2.0 * (py1 - py2 - p.Cbd * r12y_n)
                dB_dpz2 = -2.0 * (pz1 - pz2 - p.Cbd * r12z_n)

                dx1_bend = -p.k_bend / 2.0 * ( - dwcv_dr12 * B * r12x_n - wcv * dB_dr12x )
                dy1_bend = -p.k_bend / 2.0 * ( - dwcv_dr12 * B * r12y_n - wcv * dB_dr12y )
                dz1_bend = -p.k_bend / 2.0 * ( - dwcv_dr12 * B * r12z_n - wcv * dB_dr12z )

                dpx1_bend = -p.k_bend / 2.0 * wcv * dB_dpx1
                dpy1_bend = -p.k_bend / 2.0 * wcv * dB_dpy1
                dpz1_bend = -p.k_bend / 2.0 * wcv * dB_dpz1

                dx2_bend = -p.k_bend / 2.0 * ( dwcv_dr12 * B * r12x_n + wcv * dB_dr12x )
                dy2_bend = -p.k_bend / 2.0 * ( dwcv_dr12 * B * r12y_n + wcv * dB_dr12y )
                dz2_bend = -p.k_bend / 2.0 * ( dwcv_dr12 * B * r12z_n + wcv * dB_dr12z )

                dpx2_bend = -p.k_bend / 2.0 * wcv * dB_dpx2
                dpy2_bend = -p.k_bend / 2.0 * wcv * dB_dpy2
                dpz2_bend = -p.k_bend / 2.0 * wcv * dB_dpz2

                # - p.k_tilt / 2.0 * wcv * A1_sq
                # - p.k_tilt / 2.0 * wcv * A2_sq
                # - p.k_bend / 2.0 * wcv * B
                # end (x1, dx1_tilt1) (y1, dy1_tilt1) (z1, dz1_tilt1) (px1, dpx1_tilt1) (py1, dpy1_tilt1) (pz1, dpz1_tilt1) (x2, dx2_tilt1) (y2, dy2_tilt1) (z2, dz2_tilt1)
                # end (x1, dx1_tilt2) (y1, dy1_tilt2) (z1, dz1_tilt2) (x2, dx2_tilt2) (y2, dy2_tilt2) (z2, dz2_tilt2) (px2, dpx2_tilt2) (py2, dpy2_tilt2) (pz2, dpz2_tilt2)
                # end (x1, dx1_bend) (y1, dy1_bend) (z1, dz1_bend) (px1, dpx1_bend) (py1, dpy1_bend) (pz1, dpz1_bend) (x2, dx2_bend) (y2, dy2_bend) (z2, dz2_bend) (px2, dpx2_bend) (py2, dpy2_bend) (pz2, dpz2_bend)

                du.n.x[i1] += ( dx1_bend + dx1_tilt1 + dx1_tilt2 ) / p.zeta_t
                du.n.y[i1] += ( dy1_bend + dy1_tilt1 + dy1_tilt2 ) / p.zeta_t
                du.n.z[i1] += ( dz1_bend + dz1_tilt1 + dz1_tilt2 ) / p.zeta_t

                du.n.px[i1] += ( dpx1_bend + dpx1_tilt1 ) / p.zeta_r
                du.n.py[i1] += ( dpy1_bend + dpy1_tilt1 ) / p.zeta_r
                du.n.pz[i1] += ( dpz1_bend + dpz1_tilt1 ) / p.zeta_r

                du.n.x[i2] += ( dx2_bend + dx2_tilt1 + dx2_tilt2 ) / p.zeta_t
                du.n.y[i2] += ( dy2_bend + dy2_tilt1 + dy2_tilt2 ) / p.zeta_t
                du.n.z[i2] += ( dz2_bend + dz2_tilt1 + dz2_tilt2 ) / p.zeta_t

                du.n.px[i2] += ( dpx2_bend + dpx2_tilt2 ) / p.zeta_r
                du.n.py[i2] += ( dpy2_bend + dpy2_tilt2 ) / p.zeta_r
                du.n.pz[i2] += ( dpz2_bend + dpz2_tilt2 ) / p.zeta_r

            end

        end
        
    end
    
    # println("Max force: ", fMax, " | Max hydro force: ", fρMax, " | Max ρ: ", maximum(u.n.ρ), " | Min ρ: ", minimum(u.n.ρ))

end function noise!(du,u,p,t)

    p = p[1]
    
    for i in 1:length(u.n.x)

        px, py, pz = normalizeVector3D(u.n.px[i], u.n.py[i], u.n.pz[i])

        du.n.x[i] = sqrt(2*p.D_t) * sqrt(1-px^2 * p.project_noise)
        du.n.y[i] = sqrt(2*p.D_t) * sqrt(1-py^2 * p.project_noise)
        du.n.z[i] = sqrt(2*p.D_t) * sqrt(1-pz^2 * p.project_noise)
        du.n.px[i] = sqrt(2*p.D_r)
        du.n.py[i] = sqrt(2*p.D_r)
        du.n.pz[i] = sqrt(2*p.D_r)
    end

end

@addRule model=agent scope=update function updatePolarities!(uNew, u, p, t)

    p = p[1]

    for i in 1:length(u.n.x)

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