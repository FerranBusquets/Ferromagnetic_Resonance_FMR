using LinearAlgebra
using Plots

# Paràmetres físics per precessió contínua
const γ = 1.76e11  # Raó giromagnètica (rad/(s·T))
const α = 0.01     # Damping molt baix per mantenir la precessió
const B = [0.0, 0.0, 0.5]  # Camp magnètic en direcció z (Tesla)

"""
Equació de Landau-Lifshitz-Gilbert (LLG)
dm/dt = -γ/(1+α²) * [m × B + α * m × (m × B)]
"""
function llg_equation(m, B, γ, α)
    m_cross_B = cross(m, B)
    m_cross_m_cross_B = cross(m, m_cross_B)
    
    prefactor = -γ / (1 + α^2)
    dm_dt = prefactor * (m_cross_B + α * m_cross_m_cross_B)
    
    return dm_dt
end

"""
Mètode de Runge-Kutta d'ordre 4 per integrar l'equació LLG
"""
function rk4_step(m, B, dt, γ, α)
    k1 = llg_equation(m, B, γ, α)
    k2 = llg_equation(m + 0.5*dt*k1, B, γ, α)
    k3 = llg_equation(m + 0.5*dt*k2, B, γ, α)
    k4 = llg_equation(m + dt*k3, B, γ, α)
    
    m_new = m + (dt/6.0) * (k1 + 2*k2 + 2*k3 + k4)
    
    # Normalitzar per mantenir |m| = 1
    m_new = m_new / norm(m_new)
    
    return m_new
end

"""
Simulació de la dinàmica de l'spin
"""
function simulate_spin_dynamics(m0, B, T_total, dt, γ, α)
    n_steps = round(Int, T_total / dt)
    
    # Arrays per guardar la trajectòria
    m_history = zeros(3, n_steps+1)
    t_history = zeros(n_steps+1)
    
    m_history[:, 1] = m0
    t_history[1] = 0.0
    
    m = copy(m0)
    
    for i in 1:n_steps
        m = rk4_step(m, B, dt, γ, α)
        m_history[:, i+1] = m
        t_history[i+1] = i * dt
    end
    
    return t_history, m_history
end

# Condicions inicials - spin en el pla xy
m0 = [1.0, 0.0, 0.0]  # Moment magnètic inicial perpendicular al camp
m0 = m0 / norm(m0)

# Paràmetres de simulació per veure diverses precessió
T_total = 1e-9  # 1 nanosegon
dt = 1e-12      # 1 picosegon

println("Iniciant simulació LLG amb precessió contínua...")
println("Camp magnètic B = ", B, " T")
println("Damping α = ", α, " (molt baix per precessió contínua)")
println("Moment inicial m0 = ", m0)
println("\nExecutant simulació...")

# Executar simulació
t, m_hist = simulate_spin_dynamics(m0, B, T_total, dt, γ, α)

println("Simulació completada!")
println("Moment final: ", m_hist[:, end])

# Crear GIF de la precessió
println("\nCreant animació GIF...")

# Nombre de frames (agafem cada N punts per fer el GIF més ràpid)
skip_points = 100
frames_idx = 1:skip_points:size(m_hist, 2)

anim = @animate for i in frames_idx
    # Subplot 1: Trajectòria 3D
    p1 = plot(m_hist[1,1:i], m_hist[2,1:i], m_hist[3,1:i],
              linewidth=2, label="Trajectòria", color=:blue,
              xlabel="mx", ylabel="my", zlabel="mz",
              title="Precessió del Spin",
              xlims=(-1.2,1.2), ylims=(-1.2,1.2), zlims=(-1.2,1.2),
              camera=(30,30), legend=:topright, size=(400,400))
    
    # Afegir el vector de spin actual
    quiver!(p1, [0], [0], [0], 
            quiver=([m_hist[1,i]], [m_hist[2,i]], [m_hist[3,i]]),
            color=:red, linewidth=3, label="Spin m")
    
    # Afegir el camp magnètic
    quiver!(p1, [0], [0], [0],
            quiver=([0], [0], [0.5]),
            color=:green, linewidth=3, label="Camp B")
    
    # Subplot 2: Components vs temps
    t_current = t[1:i] * 1e9  # Convertir a nanosegons
    p2 = plot(t_current, m_hist[1,1:i], label="mx", linewidth=2,
              xlabel="Temps (ns)", ylabel="Components",
              title="Evolució temporal", legend=:right,
              ylims=(-1.2, 1.2))
    plot!(p2, t_current, m_hist[2,1:i], label="my", linewidth=2)
    plot!(p2, t_current, m_hist[3,1:i], label="mz", linewidth=2)
    
    # Vista superior (projecció xy)
    p3 = plot(m_hist[1,1:i], m_hist[2,1:i],
              linewidth=2, label="Projecció xy", color=:blue,
              xlabel="mx", ylabel="my",
              title="Vista superior",
              xlims=(-1.2,1.2), ylims=(-1.2,1.2),
              aspect_ratio=:equal)
    scatter!(p3, [m_hist[1,i]], [m_hist[2,i]], 
             color=:red, markersize=6, label="")
    
    # Layout combinat
    plot(p1, p2, p3, layout=@layout([a; b c]), size=(800, 900))
end

# Guardar el GIF
gif(anim, "precessio_spin.gif", fps=30)

println("GIF creat: precessio_spin.gif")
println("\nLa simulació mostra:")
println("- Precessió constant al voltant de l'eix z (camp magnètic)")
println("- Damping mínim (α=0.01) per mantenir la precessió")
println("- El spin es manté perpendicular al camp amb lleugera relaxació")