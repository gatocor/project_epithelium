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

    D_t = 1.0E0
    D_r = 0.0
    σ = 1.0                          #Rep diameter
    ε_rep = 4.0                          #Rep and Att strength
    ε_attr = 40.0                          #Rep and Att strength
    rho_star = 6.0

    #Rep
    rep_scut = 2.1
    rep_n = 12                           #Cutoff exponent
    rep_a = 1
    rep_B = 0.126

    #Attr
    attr_n = 4                          #Cutoff exponent
    attr_shalf = 1.8
    attr_scut = attr_shalf + 0.3
    attr_a = log(2.0) * ((attr_scut / attr_shalf) ^ attr_n - 1.0)
    # constant C so U_att = 0 at rho = 0 (Eq. 5)
    C_att = 0.0#0.25 * log(1.0 + exp(4.0 * rho_star))
    attr_n_al = 50
    attr_p_all = 0.99
    attr_k_al = (1/attr_p_all - 1)^(1/attr_n_al)

    #Adhesion to a plane (repulsion as hard repulsion)
    plane_z = -0.5
    plane_alpha = 0.0E1
    plane_K = 1.0
    plane_n = 4
    plane_p_all = 0.1
    plane_scut = plane_K * (1/plane_p_all - 1)^(1/plane_n)

    # w_cv parameters (Eq. 9)
    wcv_n = 12
    r_cc = 3.0 * σ
    r_ga = 0.5 * r_cc

    # Overall interaction cutoff (skip pairs beyond this distance)
    r_cut = max(attr_scut * σ, r_cc)

    # Spin model curvature parameters (Eq. 10)
    k_tilt = 2.0E1      # tilt strength
    k_bend = 0.0E-4      # bend strength

    Cbd = 0.0         # controls spontaneous curvature (0 = symmetric)

    # Overdamped dynamics
    zeta_t = 1.0E0       # translational friction
    zeta_r = 1.0E-1       # rotational "friction"

    attr_p = true

end

println("attr_a: ", attr_a)
println("attr_C: ", C_att)
println("attr_scut: ", attr_scut)
println("attr_k_al: ", plane_scut)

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

            r12x_n = r12x / r12; r12y_n = r12y / r12; r12z_n = r12z / r12

            p1_r12x = py1 * r12z_n - pz1 * r12y_n
            p1_r12y = pz1 * r12x_n - px1 * r12z_n
            p1_r12z = px1 * r12y_n - py1 * r12x_n

            p1_r12_p2x = p1_r12y * pz2 - p1_r12z * py2
            p1_r12_p2y = p1_r12z * px2 - p1_r12x * pz2
            p1_r12_p2z = p1_r12x * py2 - p1_r12y * px2

            if r12 < p.attr_scut
                pi_rij_pj = sqrt( (p1_r12_p2x)^2 + (p1_r12_p2y)^2 + (p1_r12_p2z)^2 )
                fal = pi_rij_pj^p.attr_n_al / (p.attr_k_al^p.attr_n_al + pi_rij_pj^p.attr_n_al)
                fcut = exp( p.attr_a * (1.0 + 1.0 / ( ( r12 / p.attr_scut ) ^ p.attr_n - 1.0)) )
                u.n.ρ[i1] += fcut * fal
                u.n.ρ[i2] += fcut * fal
            end

        end

        # Get forces
        for i2 in 1:length(u.n.x)

            if i1 == i2
                continue
            end

            x2, y2, z2 = u.n.x[i2], u.n.y[i2], u.n.z[i2]
            px2, py2, pz2 = u.n.px[i2], u.n.py[i2], u.n.pz[i2]

            r12x = x2 - x1; r12y = y2 - y1; r12z = z2 - z1
            r12 = sqrt(r12x^2 + r12y^2 + r12z^2)

            if r12 > p.r_cut
                continue
            end

            r12x_n = r12x / r12; r12y_n = r12y / r12; r12z_n = r12z / r12

            dr12_dx = r12x_n
            dr12_dy = r12y_n
            dr12_dz = r12z_n

            dr12x_n_dx = (1.0 - r12x_n * r12x_n) / r12
            dr12x_n_dy = -r12x_n * r12y_n / r12
            dr12x_n_dz = -r12x_n * r12z_n / r12
            dr12y_n_dx = -r12y_n * r12x_n / r12
            dr12y_n_dy = (1.0 - r12y_n * r12y_n) / r12
            dr12y_n_dz = -r12y_n * r12z_n / r12
            dr12z_n_dx = -r12z_n * r12x_n / r12
            dr12z_n_dy = -r12z_n * r12y_n / r12
            dr12z_n_dz = (1.0 - r12z_n * r12z_n) / r12

            s12 = r12 / p.σ

            # Repulsive force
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

            if s12 < p.attr_scut

                # Attractive force p1 * r12
                r12x = x2 - x1
                r12y = y2 - y1
                r12z = z2 - z1
                r12 = sqrt(r12x^2 + r12y^2 + r12z^2)

                if r12 < p.attr_scut

                    rho_1 = u.n.ρ[i1]

                    # println(i1, "-", i2)
                    # @autodiffs begin 

                    # Attractive force
                    r12x = x2 - x1
                    r12y = y2 - y1
                    r12z = z2 - z1
                    r12 = sqrt(r12x^2 + r12y^2 + r12z^2)

                    dr12_dx1 = -r12x / r12
                    dr12_dy1 = -r12y / r12
                    dr12_dz1 = -r12z / r12
                    dr12_dx2 = r12x / r12
                    dr12_dy2 = r12y / r12
                    dr12_dz2 = r12z / r12

                    r12x_n = r12x / r12; r12y_n = r12y / r12; r12z_n = r12z / r12

                    dr12x_n_dx1 = (r12x_n * r12x_n - 1.0) / r12
                    dr12x_n_dy1 = r12x_n * r12y_n / r12
                    dr12x_n_dz1 = r12x_n * r12z_n / r12
                    dr12x_n_dx2 = - (r12x_n * r12x_n - 1.0) / r12
                    dr12x_n_dy2 = - r12x_n * r12y_n / r12
                    dr12x_n_dz2 = - r12x_n * r12z_n / r12

                    dr12y_n_dx1 = r12y_n * r12x_n / r12
                    dr12y_n_dy1 = (r12y_n * r12y_n - 1.0) / r12
                    dr12y_n_dz1 = r12y_n * r12z_n / r12
                    dr12y_n_dx2 = - r12y_n * r12x_n / r12
                    dr12y_n_dy2 = - (r12y_n * r12y_n - 1.0) / r12
                    dr12y_n_dz2 = - r12y_n * r12z_n / r12
                    
                    dr12z_n_dx1 = r12z_n * r12x_n / r12
                    dr12z_n_dy1 = r12z_n * r12y_n / r12
                    dr12z_n_dz1 = (r12z_n * r12z_n - 1.0) / r12
                    dr12z_n_dx2 = - r12z_n * r12x_n / r12
                    dr12z_n_dy2 = - r12z_n * r12y_n / r12
                    dr12z_n_dz2 = - (r12z_n * r12z_n - 1.0) / r12

                    p1_r12x = py1 * r12z_n - pz1 * r12y_n
                    p1_r12y = pz1 * r12x_n - px1 * r12z_n
                    p1_r12z = px1 * r12y_n - py1 * r12x_n

                    dp1_r12x_dx1 = py1 * dr12z_n_dx1 - pz1 * dr12y_n_dx1
                    dp1_r12x_dy1 = py1 * dr12z_n_dy1 - pz1 * dr12y_n_dy1
                    dp1_r12x_dz1 = py1 * dr12z_n_dz1 - pz1 * dr12y_n_dz1
                    dp1_r12x_dx2 = py1 * dr12z_n_dx2 - pz1 * dr12y_n_dx2
                    dp1_r12x_dy2 = py1 * dr12z_n_dy2 - pz1 * dr12y_n_dy2
                    dp1_r12x_dz2 = py1 * dr12z_n_dz2 - pz1 * dr12y_n_dz2
                    dp1_r12x_dpx1 = 0.0
                    dp1_r12x_dpy1 = r12z_n
                    dp1_r12x_dpz1 = -r12y_n

                    dp1_r12y_dx1 = pz1 * dr12x_n_dx1 - px1 * dr12z_n_dx1
                    dp1_r12y_dy1 = pz1 * dr12x_n_dy1 - px1 * dr12z_n_dy1
                    dp1_r12y_dz1 = pz1 * dr12x_n_dz1 - px1 * dr12z_n_dz1
                    dp1_r12y_dx2 = pz1 * dr12x_n_dx2 - px1 * dr12z_n_dx2
                    dp1_r12y_dy2 = pz1 * dr12x_n_dy2 - px1 * dr12z_n_dy2
                    dp1_r12y_dz2 = pz1 * dr12x_n_dz2 - px1 * dr12z_n_dz2
                    dp1_r12y_dpx1 = -r12z_n
                    dp1_r12y_dpy1 = 0.0
                    dp1_r12y_dpz1 = r12x_n

                    dp1_r12z_dx1 = px1 * dr12y_n_dx1 - py1 * dr12x_n_dx1
                    dp1_r12z_dy1 = px1 * dr12y_n_dy1 - py1 * dr12x_n_dy1
                    dp1_r12z_dz1 = px1 * dr12y_n_dz1 - py1 * dr12x_n_dz1
                    dp1_r12z_dx2 = px1 * dr12y_n_dx2 - py1 * dr12x_n_dx2
                    dp1_r12z_dy2 = px1 * dr12y_n_dy2 - py1 * dr12x_n_dy2
                    dp1_r12z_dz2 = px1 * dr12y_n_dz2 - py1 * dr12x_n_dz2
                    dp1_r12z_dpx1 = r12y_n
                    dp1_r12z_dpy1 = -r12x_n
                    dp1_r12z_dpz1 = 0.0

                    p1_r12_p2x = p1_r12y * pz2 - p1_r12z * py2
                    p1_r12_p2y = p1_r12z * px2 - p1_r12x * pz2
                    p1_r12_p2z = p1_r12x * py2 - p1_r12y * px2

                    dp1_r12_p2x_dx1 = dp1_r12y_dx1 * pz2 - dp1_r12z_dx1 * py2
                    dp1_r12_p2x_dy1 = dp1_r12y_dy1 * pz2 - dp1_r12z_dy1 * py2
                    dp1_r12_p2x_dz1 = dp1_r12y_dz1 * pz2 - dp1_r12z_dz1 * py2
                    dp1_r12_p2x_dx2 = dp1_r12y_dx2 * pz2 - dp1_r12z_dx2 * py2
                    dp1_r12_p2x_dy2 = dp1_r12y_dy2 * pz2 - dp1_r12z_dy2 * py2
                    dp1_r12_p2x_dz2 = dp1_r12y_dz2 * pz2 - dp1_r12z_dz2 * py2
                    dp1_r12_p2x_dpx1 = dp1_r12y_dpx1 * pz2 - dp1_r12z_dpx1 * py2
                    dp1_r12_p2x_dpy1 = dp1_r12y_dpy1 * pz2 - dp1_r12z_dpy1 * py2
                    dp1_r12_p2x_dpz1 = dp1_r12y_dpz1 * pz2 - dp1_r12z_dpz1 * py2
                    dp1_r12_p2x_dpx2 = 0.0
                    dp1_r12_p2x_dpy2 = -p1_r12z
                    dp1_r12_p2x_dpz2 = p1_r12y

                    dp1_r12_p2y_dx1 = dp1_r12z_dx1 * px2 - dp1_r12x_dx1 * pz2
                    dp1_r12_p2y_dy1 = dp1_r12z_dy1 * px2 - dp1_r12x_dy1 * pz2
                    dp1_r12_p2y_dz1 = dp1_r12z_dz1 * px2 - dp1_r12x_dz1 * pz2
                    dp1_r12_p2y_dx2 = dp1_r12z_dx2 * px2 - dp1_r12x_dx2 * pz2
                    dp1_r12_p2y_dy2 = dp1_r12z_dy2 * px2 - dp1_r12x_dy2 * pz2
                    dp1_r12_p2y_dz2 = dp1_r12z_dz2 * px2 - dp1_r12x_dz2 * pz2
                    dp1_r12_p2y_dpx1 = dp1_r12z_dpx1 * px2 - dp1_r12x_dpx1 * pz2
                    dp1_r12_p2y_dpy1 = dp1_r12z_dpy1 * px2 - dp1_r12x_dpy1 * pz2
                    dp1_r12_p2y_dpz1 = dp1_r12z_dpz1 * px2 - dp1_r12x_dpz1 * pz2
                    dp1_r12_p2y_dpx2 = p1_r12z
                    dp1_r12_p2y_dpy2 = 0.0
                    dp1_r12_p2y_dpz2 = -p1_r12x

                    dp1_r12_p2z_dx1 = dp1_r12x_dx1 * py2 - dp1_r12y_dx1 * px2
                    dp1_r12_p2z_dy1 = dp1_r12x_dy1 * py2 - dp1_r12y_dy1 * px2
                    dp1_r12_p2z_dz1 = dp1_r12x_dz1 * py2 - dp1_r12y_dz1 * px2
                    dp1_r12_p2z_dx2 = dp1_r12x_dx2 * py2 - dp1_r12y_dx2 * px2
                    dp1_r12_p2z_dy2 = dp1_r12x_dy2 * py2 - dp1_r12y_dy2 * px2
                    dp1_r12_p2z_dz2 = dp1_r12x_dz2 * py2 - dp1_r12y_dz2 * px2
                    dp1_r12_p2z_dpx1 = dp1_r12x_dpx1 * py2 - dp1_r12y_dpx1 * px2
                    dp1_r12_p2z_dpy1 = dp1_r12x_dpy1 * py2 - dp1_r12y_dpy1 * px2
                    dp1_r12_p2z_dpz1 = dp1_r12x_dpz1 * py2 - dp1_r12y_dpz1 * px2
                    dp1_r12_p2z_dpx2 = -p1_r12y
                    dp1_r12_p2z_dpy2 = p1_r12x
                    dp1_r12_p2z_dpz2 = 0.0

                    p1_r12_p2 = sqrt( (p1_r12_p2x)^2 + (p1_r12_p2y)^2 + (p1_r12_p2z)^2 )

                    dp1_r12_p2_dp1_r12_p2x = p1_r12_p2x / p1_r12_p2
                    dp1_r12_p2_dp1_r12_p2y = p1_r12_p2y / p1_r12_p2
                    dp1_r12_p2_dp1_r12_p2z = p1_r12_p2z / p1_r12_p2

                    fcut = exp( p.attr_a * ( 1.0 + 1.0 / ( ( r12 / p.attr_scut ) ^ p.attr_n - 1.0 ) ) )
                    dfcut_dr12 = - fcut * p.attr_a * p.attr_n * r12 ^ ( p.attr_n - 1.0 ) / ( p.σ * ( ( r12 / p.attr_scut ) ^ p.attr_n - 1.0 ) ^ 2 * p.attr_scut ^ p.attr_n )
                    dfcut_dx1 = dfcut_dr12 * dr12_dx1
                    dfcut_dy1 = dfcut_dr12 * dr12_dy1
                    dfcut_dz1 = dfcut_dr12 * dr12_dz1
                    dfcut_dx2 = dfcut_dr12 * dr12_dx2
                    dfcut_dy2 = dfcut_dr12 * dr12_dy2
                    dfcut_dz2 = dfcut_dr12 * dr12_dz2

                    fall = p1_r12_p2^p.attr_n_al / (p.attr_k_al^p.attr_n_al + p1_r12_p2^p.attr_n_al)
                    dfall_dp1_r12_p2 = p.attr_n_al * p1_r12_p2^(p.attr_n_al - 1.0) * p.attr_k_al^p.attr_n_al / ( ( p.attr_k_al^p.attr_n_al + p1_r12_p2^p.attr_n_al ) ^ 2 )
                    dfall_dx1 = dfall_dp1_r12_p2 * (
                            dp1_r12_p2_dp1_r12_p2x * dp1_r12_p2x_dx1 +
                            dp1_r12_p2_dp1_r12_p2y * dp1_r12_p2y_dx1 +
                            dp1_r12_p2_dp1_r12_p2z * dp1_r12_p2z_dx1
                        )
                    dfall_dy1 = dfall_dp1_r12_p2 * (
                            dp1_r12_p2_dp1_r12_p2x * dp1_r12_p2x_dy1 +
                            dp1_r12_p2_dp1_r12_p2y * dp1_r12_p2y_dy1 +
                            dp1_r12_p2_dp1_r12_p2z * dp1_r12_p2z_dy1
                        )
                    dfall_dz1 = dfall_dp1_r12_p2 * (
                            dp1_r12_p2_dp1_r12_p2x * dp1_r12_p2x_dz1 +
                            dp1_r12_p2_dp1_r12_p2y * dp1_r12_p2y_dz1 +
                            dp1_r12_p2_dp1_r12_p2z * dp1_r12_p2z_dz1
                        )
                    dfall_dx2 = dfall_dp1_r12_p2 * (
                            dp1_r12_p2_dp1_r12_p2x * dp1_r12_p2x_dx2 +
                            dp1_r12_p2_dp1_r12_p2y * dp1_r12_p2y_dx2 +
                            dp1_r12_p2_dp1_r12_p2z * dp1_r12_p2z_dx2
                        )
                    dfall_dy2 = dfall_dp1_r12_p2 * (
                            dp1_r12_p2_dp1_r12_p2x * dp1_r12_p2x_dy2 +
                            dp1_r12_p2_dp1_r12_p2y * dp1_r12_p2y_dy2 +
                            dp1_r12_p2_dp1_r12_p2z * dp1_r12_p2z_dy2
                        )
                    dfall_dz2 = dfall_dp1_r12_p2 * (
                            dp1_r12_p2_dp1_r12_p2x * dp1_r12_p2x_dz2 +
                            dp1_r12_p2_dp1_r12_p2y * dp1_r12_p2y_dz2 +
                            dp1_r12_p2_dp1_r12_p2z * dp1_r12_p2z_dz2
                        )
                    dfall_dpx1 = dfall_dp1_r12_p2 * (
                            dp1_r12_p2_dp1_r12_p2x * dp1_r12_p2x_dpx1 +
                            dp1_r12_p2_dp1_r12_p2y * dp1_r12_p2y_dpx1 +
                            dp1_r12_p2_dp1_r12_p2z * dp1_r12_p2z_dpx1
                        )
                    dfall_dpy1 = dfall_dp1_r12_p2 * (
                            dp1_r12_p2_dp1_r12_p2x * dp1_r12_p2x_dpy1 +
                            dp1_r12_p2_dp1_r12_p2y * dp1_r12_p2y_dpy1 +
                            dp1_r12_p2_dp1_r12_p2z * dp1_r12_p2z_dpy1
                        )
                    dfall_dpz1 = dfall_dp1_r12_p2 * (
                            dp1_r12_p2_dp1_r12_p2x * dp1_r12_p2x_dpz1 +
                            dp1_r12_p2_dp1_r12_p2y * dp1_r12_p2y_dpz1 +
                            dp1_r12_p2_dp1_r12_p2z * dp1_r12_p2z_dpz1
                        )
                    dfall_dpx2 = dfall_dp1_r12_p2 * (
                            dp1_r12_p2_dp1_r12_p2x * dp1_r12_p2x_dpx2 +
                            dp1_r12_p2_dp1_r12_p2y * dp1_r12_p2y_dpx2 +
                            dp1_r12_p2_dp1_r12_p2z * dp1_r12_p2z_dpx2
                        )
                    dfall_dpy2 = dfall_dp1_r12_p2 * (
                            dp1_r12_p2_dp1_r12_p2x * dp1_r12_p2x_dpy2 +
                            dp1_r12_p2_dp1_r12_p2y * dp1_r12_p2y_dpy2 +
                            dp1_r12_p2_dp1_r12_p2z * dp1_r12_p2z_dpy2
                        )
                    dfall_dpz2 = dfall_dp1_r12_p2 * (
                            dp1_r12_p2_dp1_r12_p2x * dp1_r12_p2x_dpz2 +
                            dp1_r12_p2_dp1_r12_p2y * dp1_r12_p2y_dpz2 +
                            dp1_r12_p2_dp1_r12_p2z * dp1_r12_p2z_dpz2
                        ) 

                    feff = fcut * fall
                    dfeff_dfcut = fall
                    dfeff_dfall = fcut
                    dfeff_dx1 = dfeff_dfcut * dfcut_dx1 + dfeff_dfall * dfall_dx1
                    dfeff_dy1 = dfeff_dfcut * dfcut_dy1 + dfeff_dfall * dfall_dy1
                    dfeff_dz1 = dfeff_dfcut * dfcut_dz1 + dfeff_dfall * dfall_dz1
                    dfeff_dx2 = dfeff_dfcut * dfcut_dx2 + dfeff_dfall * dfall_dx2
                    dfeff_dy2 = dfeff_dfcut * dfcut_dy2 + dfeff_dfall * dfall_dy2
                    dfeff_dz2 = dfeff_dfcut * dfcut_dz2 + dfeff_dfall * dfall_dz2
                    dfeff_dpx1 = dfeff_dfall * dfall_dpx1
                    dfeff_dpy1 = dfeff_dfall * dfall_dpy1
                    dfeff_dpz1 = dfeff_dfall * dfall_dpz1
                    dfeff_dpx2 = dfeff_dfall * dfall_dpx2
                    dfeff_dpy2 = dfeff_dfall * dfall_dpy2
                    dfeff_dpz2 = dfeff_dfall * dfall_dpz2

                    dU_drho_1 = -1.0 / (exp(4.0 * (rho_1 - p.rho_star)) + 1.0)

                    # Derivatives for rho1 terms
                    dx1_ = -p.ε_attr * dU_drho_1 * dfeff_dx1
                    dy1_ = -p.ε_attr * dU_drho_1 * dfeff_dy1
                    dz1_ = -p.ε_attr * dU_drho_1 * dfeff_dz1
                    dpx1_ = -p.ε_attr * dU_drho_1 * dfeff_dpx1
                    dpy1_ = -p.ε_attr * dU_drho_1 * dfeff_dpy1
                    dpz1_ = -p.ε_attr * dU_drho_1 * dfeff_dpz1

                    dx2_ = -p.ε_attr * dU_drho_1 * dfeff_dx2
                    dy2_ = -p.ε_attr * dU_drho_1 * dfeff_dy2
                    dz2_ = -p.ε_attr * dU_drho_1 * dfeff_dz2
                    dpx2_ = -p.ε_attr * dU_drho_1 * dfeff_dpx2
                    dpy2_ = -p.ε_attr * dU_drho_1 * dfeff_dpy2
                    dpz2_ = -p.ε_attr * dU_drho_1 * dfeff_dpz2

                    # r12
                    # end (x1, dr12_dx1) (y1, dr12_dy1) (z1, dr12_dz1) (x2, dr12_dx2) (y2, dr12_dy2) (z2, dr12_dz2)

                    # r12x_n
                    # end (x1, dr12x_n_dx1) (y1, dr12x_n_dy1) (z1, dr12x_n_dz1) (x2, dr12x_n_dx2) (y2, dr12x_n_dy2) (z2, dr12x_n_dz2)

                    # r12y_n
                    # end (x1, dr12y_n_dx1) (y1, dr12y_n_dy1) (z1, dr12y_n_dz1) (x2, dr12y_n_dx2) (y2, dr12y_n_dy2) (z2, dr12y_n_dz2)

                    # r12z_n
                    # end (x1, dr12z_n_dx1) (y1, dr12z_n_dy1) (z1, dr12z_n_dz1) (x2, dr12z_n_dx2) (y2, dr12z_n_dy2) (z2, dr12z_n_dz2)

                    # p1_r12x
                    # end (x1, dp1_r12x_dx1) (y1, dp1_r12x_dy1) (z1, dp1_r12x_dz1) (x2, dp1_r12x_dx2) (y2, dp1_r12x_dy2) (z2, dp1_r12x_dz2) (px1, dp1_r12x_dpx1) (py1, dp1_r12x_dpy1) (pz1, dp1_r12x_dpz1)

                    # p1_r12y
                    # end (x1, dp1_r12y_dx1) (y1, dp1_r12y_dy1) (z1, dp1_r12y_dz1) (x2, dp1_r12y_dx2) (y2, dp1_r12y_dy2) (z2, dp1_r12y_dz2) (px1, dp1_r12y_dpx1) (py1, dp1_r12y_dpy1) (pz1, dp1_r12y_dpz1)

                    # p1_r12z
                    # end (x1, dp1_r12z_dx1) (y1, dp1_r12z_dy1) (z1, dp1_r12z_dz1) (x2, dp1_r12z_dx2) (y2, dp1_r12z_dy2) (z2, dp1_r12z_dz2) (px1, dp1_r12z_dpx1) (py1, dp1_r12z_dpy1) (pz1, dp1_r12z_dpz1)

                    # p1_r12_p2x
                    # end (x1, dp1_r12_p2x_dx1) (y1, dp1_r12_p2x_dy1) (z1, dp1_r12_p2x_dz1) (x2, dp1_r12_p2x_dx2) (y2, dp1_r12_p2x_dy2) (z2, dp1_r12_p2x_dz2) (px1, dp1_r12_p2x_dpx1) (py1, dp1_r12_p2x_dpy1) (pz1, dp1_r12_p2x_dpz1) (px2, dp1_r12_p2x_dpx2) (py2, dp1_r12_p2x_dpy2) (pz2, dp1_r12_p2x_dpz2)

                    # p1_r12_p2y
                    # end (x1, dp1_r12_p2y_dx1) (y1, dp1_r12_p2y_dy1) (z1, dp1_r12_p2y_dz1) (x2, dp1_r12_p2y_dx2) (y2, dp1_r12_p2y_dy2) (z2, dp1_r12_p2y_dz2) (px1, dp1_r12_p2y_dpx1) (py1, dp1_r12_p2y_dpy1) (pz1, dp1_r12_p2y_dpz1) (px2, dp1_r12_p2y_dpx2) (py2, dp1_r12_p2y_dpy2) (pz2, dp1_r12_p2y_dpz2)

                    # p1_r12_p2z
                    # end (x1, dp1_r12_p2z_dx1) (y1, dp1_r12_p2z_dy1) (z1, dp1_r12_p2z_dz1) (x2, dp1_r12_p2z_dx2) (y2, dp1_r12_p2z_dy2) (z2, dp1_r12_p2z_dz2) (px1, dp1_r12_p2z_dpx1) (py1, dp1_r12_p2z_dpy1) (pz1, dp1_r12_p2z_dpz1) (px2, dp1_r12_p2z_dpx2) (py2, dp1_r12_p2z_dpy2) (pz2, dp1_r12_p2z_dpz2)

                    # p1_r12_p2
                    # end (p1_r12_p2x, dp1_r12_p2_dp1_r12_p2x) (p1_r12_p2y, dp1_r12_p2_dp1_r12_p2y) (p1_r12_p2z, dp1_r12_p2_dp1_r12_p2z)

                    # fcut
                    # end (x1, dfcut_dx1) (y1, dfcut_dy1) (z1, dfcut_dz1) (x2, dfcut_dx2) (y2, dfcut_dy2) (z2, dfcut_dz2)

                    # fall
                    # end (x1, dfall_dx1) (y1, dfall_dy1) (z1, dfall_dz1) (x2, dfall_dx2) (y2, dfall_dy2) (z2, dfall_dz2) (px1, dfall_dpx1) (py1, dfall_dpy1) (pz1, dfall_dpz1) (px2, dfall_dpx2) (py2, dfall_dpy2) (pz2, dfall_dpz2)

                    # feff
                    # end (x1, dfeff_dx1) (y1, dfeff_dy1) (z1, dfeff_dz1) (x2, dfeff_dx2) (y2, dfeff_dy2) (z2, dfeff_dz2) (px1, dfeff_dpx1) (py1, dfeff_dpy1) (pz1, dfeff_dpz1) (px2, dfeff_dpx2) (py2, dfeff_dpy2) (pz2, dfeff_dpz2)

                    # U1 = 0.25 * log(1.0 + exp(-4.0 * (rho_1 - p.rho_star)))
                    # end (rho_1, dU_drho_1)

                    # -p.ε_attr * dU_drho_1 * feff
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

                du.n.x[i1] += ( dx1_bend + dx1_tilt1 ) / p.zeta_t
                du.n.y[i1] += ( dy1_bend + dy1_tilt1 ) / p.zeta_t
                du.n.z[i1] += ( dz1_bend + dz1_tilt1 ) / p.zeta_t

                du.n.px[i1] += ( dpx1_bend + dpx1_tilt1 ) / p.zeta_r
                du.n.py[i1] += ( dpy1_bend + dpy1_tilt1 ) / p.zeta_r
                du.n.pz[i1] += ( dpz1_bend + dpz1_tilt1 ) / p.zeta_r

                du.n.x[i2] += ( dx2_bend + dx2_tilt1 ) / p.zeta_t
                du.n.y[i2] += ( dy2_bend + dy2_tilt1 ) / p.zeta_t
                du.n.z[i2] += ( dz2_bend + dz2_tilt1 ) / p.zeta_t

                du.n.px[i2] += ( dpx2_bend ) / p.zeta_r
                du.n.py[i2] += ( dpy2_bend ) / p.zeta_r
                du.n.pz[i2] += ( dpz2_bend ) / p.zeta_r

            end

        end

        # Repulsive force from plane
        x1 = u.n.x[i1]; y1 = u.n.y[i1]; z1 = u.n.z[i1]
        px1 = u.n.px[i1]; py1 = u.n.py[i1]; pz1 = u.n.pz[i1]
        p1 = sqrt( px1^2 + py1^2 + pz1^2 )
        px1 /= p1; py1 /= p1; pz1 /= p1

        sz1 = z1 / p.σ - plane_z
        if sz1 < p.rep_scut

            frep = exp( p.rep_a * ( 1.0 + 1.0 / ( ( sz1 / p.rep_scut ) ^ p.rep_n - 1.0 ) ) )
            
            dfrep_dr12 = - frep * p.rep_a * p.rep_n * sz1^(p.rep_n - 1.0) / ( p.σ * ( ( sz1 / p.rep_scut ) ^ p.rep_n - 1.0 )^2 * p.rep_scut^p.rep_n )
            
            A = exp( -20.0 * ( sz1 - 1.0 ) + p.rep_B )
            dA_dr12 = -20.0 / p.σ * A
            
            dU_rep_dr = A * dfrep_dr12 + frep * dA_dr12 / 2
            du.n.z[i1] -= p.ε_rep * dU_rep_dr / p.zeta_t
        end

        # Adhesive force from plane
        if false#sz1 < p.plane_scut-p.r

            # @autodiffs begin

            fadh = - p.plane_alpha^p.plane_n / ( p.plane_K^p.plane_n + ( sz1 + p.r )^p.plane_n )

            dfadh_dsz1 = p.plane_n * p.plane_alpha^p.plane_n * ( sz1 + p.r )^(p.plane_n - 1.0) / ( p.σ * ( p.plane_K^p.plane_n + ( sz1 + p.r )^p.plane_n )^2 )

            # fadh
            # end (sz1, dfadh_dsz1)

            du.n.z[i1] -= dfadh_dsz1 / p.zeta_t

        end

    end

    # println("Max force: ", fMax, " | Max hydro force: ", fρMax, " | Max ρ: ", maximum(u.n.ρ), " | Min ρ: ", minimum(u.n.ρ))

end function noise!(du,u,p,t)

    p = p[1]
    
    for i in 1:length(u.n.x)
        du.n.x[i] = sqrt(2*p.D_t)
        du.n.y[i] = sqrt(2*p.D_t)
        du.n.z[i] = sqrt(2*p.D_t)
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