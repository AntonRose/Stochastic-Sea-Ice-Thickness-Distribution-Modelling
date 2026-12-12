using Plots
using LinearAlgebra

# Constants

const rho_i = 917.0
const L_i = 333.4e3
const k_i = 2.2
const sigma_0 = 316.0
const sigma_T = 3.9
const alpha_i = 0.68
const alpha_w = 0.20
const nu_0 = 0.1 / (360 * 86400)

# Values

const ΔF_0 = 0.0
const H_eq = 1.5
const L = 1.0e5
const U = 0.1
const kappa = 6.02e-7
const lambda = 0.67
const f_0 = kappa / H_eq

const t_m = L / U
const t_D = H_eq^2 / kappa
const tau = t_m / t_D

# From 2015 paper

const epsilon_ss = 0.046
const k_1 = 0.048
const k_2 = 0.025
const q_ss = 1.84
const H_ss = 0.52

# Climatology from Maykut and Untersteiner 1971 Table 1

const MU71_conversion = 4184e4 / (30.4375 * 86400)

const F_S_month = MU71_conversion * [0, 0, 1.9, 9.9, 17.7, 19.2, 13.6, 9.0, 3.7, 0.4, 0, 0]
const F_L_month = MU71_conversion * [10.4, 10.3, 10.3, 11.6, 15.1, 18.0, 19.1, 18.7, 16.5, 13.9, 11.2, 10.9]
const F_SH_month = MU71_conversion * [1.18, 0.76, 0.72, 0.29, -0.45, -0.39, -0.30, -0.40, -0.17, 0.10, 0.56, 0.79]
const F_LH_month = MU71_conversion * [0, -0.02, -0.03, -0.09, -0.46, -0.70, -0.64, -0.66, -0.39, -0.19, -0.01, -0.01]

const F_0_month = sigma_0 .- F_L_month .- F_SH_month .-F_LH_month

const F_B_MU71 = (MU71_conversion / 12) * 1.5

# Growth term functions

albedo(h) = (alpha_w + alpha_i)/2 + (alpha_w - alpha_i)/2 * tanh(-h / lambda)

@inline function periodic_interp(F::AbstractVector{<:Real}, t::Real)
    s  = (mod(t, 360) - 15) / 30     # position in units of months, node 1 at s = 0
    i  = floor(Int, s)               # -1 … 11
    w  = s - i                       # weight in [0, 1)
    k  = mod1(i + 1, 12)             # left node  (i = -1 → December)
    ki = mod1(i + 2, 12)             # right node (December → January)
    return (1 - w) * F[k] + w * F[ki]
end

function surface_temp(h, alpha, F_S, F_0, ΔF_0)
    h == 0 && return 0.0
    T = ((1 - alpha)*F_S - F_0 + ΔF_0) / (sigma_T + k_i/h)
    return min(T, 0.0)
end

function growth_rate(h, alpha, F_S, F_0, ΔF_0, F_B)
    T = surface_temp(h, alpha, F_S, F_0, ΔF_0)
    return (1 / (rho_i * L_i)) * (-(1 - alpha)*F_S + F_0 + sigma_T * T - ΔF_0 - F_B) - nu_0 * h
end

# T1 = surface_temp(3, albedo(3), F_S_month[7], F_0_month[7], 0)
# G1 = growth_rate(3, albedo(3), F_S_month[7], F_0_month[7], 0, F_B_MU71)


# println(T1, " ", G1)

const Δh = 0.025
const h_max = 10.0
h_grid = 0.01:Δh:h_max
Nh = length(h_grid)
h_int = h_grid[2:Nh-1]


const Δt = 0.05
const t_year = 30
const t_max = 400

Nt = round(Int, t_year / Δt)
Nsteps = round(Int, t_max / Δt)


function build_f_table(h_grid, Δt, ΔF_0, F_B)
    h_dim = H_eq .* h_grid
    alpha_h = albedo.(h_dim)
    ftab = Matrix{Float64}(undef, length(h_grid), Nt)

    for n in 1:Nt
        t_days = 12 * (n - 1) * Δt
        F_S_t = periodic_interp(F_S_month, t_days)
        F_0_t = periodic_interp(F_0_month, t_days)
        ftab[:, n] .= growth_rate.(h_dim, alpha_h, F_S_t, F_0_t, ΔF_0, F_B) ./ f_0
    end
    return ftab
end

const c_1 = Δt / (4 * Δh)
const c_2 = k_2 * Δt / (2 * Δh^2)

ftab    = build_f_table(h_grid, Δt, ΔF_0, F_B_MU71)
phi_tab = k_1 .- tau .* ftab

# FPE discretisation

function run_fpe(phi_tab, g0, Nsteps; save_every = 50)
    Nh, Nt = size(phi_tab)
    g = copy(g0)
    g_avg = zeros(length(g0))
    B_diag = fill(1 + 2c_2, Nh - 2)
    C_diag = fill(1 - 2c_2, Nh - 2)
    times, snaps = [0.0], [copy(g)]

    for n in 0:Nsteps-1
        k_now  = mod(n,     Nt) + 1
        k_next = mod(n + 1, Nt) + 1
        phi_now  = @view phi_tab[:, k_now]
        phi_next = @view phi_tab[:, k_next]

        B = Tridiagonal( c_1 .* phi_next[2:Nh-2] .- c_2,
                        B_diag,
                        .-(c_1 .* phi_next[3:Nh-1] .+ c_2))
        C = Tridiagonal( c_2 .- c_1 .* phi_now[2:Nh-2],
                        C_diag,
                        c_2 .+ c_1 .* phi_now[3:Nh-1])

        g = B \ (C * g)

        m = Δh * sum(g)
        g ./= m

        if n >= Nsteps - Nt
            g_avg .+= g
        end

        if mod(n+1, save_every) == 0
            push!(times, (n + 1) * Δt)
            push!(snaps, copy(g))
        end
    end
    g_avg ./= Nt
    return times, snaps, g_avg
end

phi_ss = reshape(k_1 .- epsilon_ss ./ collect(h_grid), :, 1)

g0 = h_int .^ q_ss .* exp.(-h_int ./ H_ss)
g0 ./= Δh * sum(g0)

times, snaps, avg = run_fpe(phi_tab, g0, Nsteps; save_every = 100)

g_exact = h_int .^ q_ss .* exp.(-h_int ./ H_ss)
g_exact ./= sum(g_exact) * Δh

# p = plot(h_int, snaps[end], label = "numerical")
# plot!(h_int, g_exact, label = "exact", linestyle = :dash)
# display(p)

# println(maximum(abs.(snaps[end] .- g_exact)))
p = plot(xlabel = "h (m)", ylabel = "g(h)", xlims = (0, 6))
for k in length(snaps)-5:length(snaps)
    plot!(p, H_eq .* h_grid, [0.0; snaps[k]; 0.0], label = "day $(mod(round(Int, 12 * times[k]), 360))")
end
display(p)

hbar_annual = H_eq * Δh * sum(h_int .* avg)
