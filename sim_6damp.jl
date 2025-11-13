using DifferentialEquations
using Plots
using LinearAlgebra

# Parámetros de la ecuación LLG
const γ = 1.76e11  # Razón giromagnética (rad/s/T)
const Ms = 1.0     # Magnetización de saturación (normalizada)

# Campo magnético efectivo (Tesla)
H_ext = [0.0, 0.0, 0.1]  # Campo externo en dirección z

# Ecuación de Landau-Lifshitz-Gilbert
function llg!(dm, m, α, t)
    H_eff = H_ext
    
    # Término de precesión: -γ/(1+α²) * m × H_eff
    cross_mH = cross(m, H_eff)
    
    # Término de damping: -γα/(1+α²) * m × (m × H_eff)
    cross_m_mH = cross(m, cross_mH)
    
    # Ecuación LLG completa
    prefactor = -γ / (1 + α^2)
    dm .= prefactor * (cross_mH + α * cross_m_mH)
end

# Condición inicial: magnetización en dirección x-y
m0 = normalize([1.0, 0.5, 0.1])

# Diferentes valores de damping a comparar
α_values = [0.01, 0.05, 0.1, 0.3, 0.5, 1.0]
colors = [:red, :orange, :yellow, :green, :blue, :purple]

# Parámetros de tiempo
tspan = (0.0, 2e-9)  # 2 nanosegundos
dt = 2e-12           # paso de tiempo de 2 picosegundos

println("Resolviendo ecuaciones LLG para α = $α_values...")

# Resolver para cada valor de damping
solutions = []
for α in α_values
    prob = ODEProblem(llg!, m0, tspan, α)
    sol = solve(prob, Tsit5(), saveat=dt)
    push!(solutions, sol)
end

# Extraer datos de todas las soluciones
all_mx = [[u[1] for u in sol.u] for sol in solutions]
all_my = [[u[2] for u in sol.u] for sol in solutions]
all_mz = [[u[3] for u in sol.u] for sol in solutions]
t = solutions[1].t * 1e9  # Convertir a nanosegundos

println("Generando animación con 6 simulaciones...")

# Crear animación
anim = @animate for i in 1:15:length(solutions[1].t)
    plots = []
    
    for (idx, α) in enumerate(α_values)
        mx = all_mx[idx]
        my = all_my[idx]
        mz = all_mz[idx]
        
        # Trayectoria 3D para cada valor de α
        p = plot3d(mx[1:i], my[1:i], mz[1:i],
                   xlabel="mx", ylabel="my", zlabel="mz",
                   title="α = $α",
                   label="", lw=2, color=colors[idx],
                   xlims=(-1.1, 1.1), ylims=(-1.1, 1.1), zlims=(-1.1, 1.1),
                   camera=(30, 30),
                   titlefontsize=10)
        
        # Esfera unitaria semi-transparente
        θ = range(0, 2π, length=30)
        ϕ = range(0, π, length=30)
        x_sphere = [cos(θ)*sin(ϕ) for θ in θ, ϕ in ϕ]
        y_sphere = [sin(θ)*sin(ϕ) for θ in θ, ϕ in ϕ]
        z_sphere = [cos(ϕ) for θ in θ, ϕ in ϕ]
        surface!(x_sphere, y_sphere, z_sphere, alpha=0.05, color=:gray, legend=false)
        
        # Vector de campo magnético
        quiver!([0], [0], [0], quiver=([0], [0], [0.3]), 
                color=:black, linewidth=2, arrow=true, label="")
        
        # Vector actual de magnetización
        scatter!([mx[i]], [my[i]], [mz[i]], markersize=6, 
                color=colors[idx], label="", markerstrokewidth=0)
        
        # Flecha desde origen al punto actual
        plot!([0, mx[i]], [0, my[i]], [0, mz[i]], 
              color=colors[idx], lw=3, alpha=0.5, label="")
        
        push!(plots, p)
    end
    
    # Agregar gráfica de evolución temporal de mz (todas juntas)
    p_time = plot(title="Componente mz vs Tiempo", 
                  xlabel="Tiempo (ns)", ylabel="mz",
                  legend=:bottomright, ylims=(-0.2, 1.1))
    
    for (idx, α) in enumerate(α_values)
        plot!(t[1:i], all_mz[idx][1:i], 
              label="α=$α", lw=2, color=colors[idx])
    end
    
    # Campo objetivo
    hline!([1.0], label="Campo aplicado", ls=:dash, color=:black, lw=2)
    
    # Agregar tiempo actual
    annotate!(t[i]*0.5, 1.05, text("t = $(round(t[i], digits=3)) ns", 10))
    
    # Layout: 2x3 para las trayectorias 3D + 1 gráfica temporal abajo
    plot(plots[1], plots[2], plots[3], 
         plots[4], plots[5], plots[6],
         p_time,
         layout=@layout([grid(2,3); a{0.3h}]),
         size=(1500, 900))
end

# Guardar animación
output_file = "llg_damping_comparison.gif"
gif(anim, output_file, fps=20)
println("✓ Animación guardada en: $output_file")

# Plot final comparativo
p_final = plot(title="Evolución de mz - Comparación de Damping", 
               xlabel="Tiempo (ns)", ylabel="mz",
               legend=:bottomright, size=(1000, 600), lw=2)

for (idx, α) in enumerate(α_values)
    plot!(t, all_mz[idx], label="α=$α", color=colors[idx])
end

hline!([1.0], label="Equilibrio", ls=:dash, color=:black, lw=2)

display(p_final)

println("\n" * "="^60)
println("Simulación completada!")
println("="^60)
println("Campo magnético aplicado: H = $H_ext T (dirección +z)")
println("Magnetización inicial: m₀ = $m0")
println("\nComparación de tiempos de relajación:")
for (idx, α) in enumerate(α_values)
    # Encontrar tiempo cuando mz > 0.95 (95% de relajación)
    mz = all_mz[idx]
    relax_idx = findfirst(x -> x > 0.95, mz)
    if relax_idx !== nothing
        t_relax = t[relax_idx]
        println("  α = $α  →  t_relax ≈ $(round(t_relax, digits=3)) ns")
    end
end
println("="^60)