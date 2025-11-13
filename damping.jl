using DifferentialEquations
using Plots
using LinearAlgebra

# Parámetros de la ecuación LLG
const γ = 1.76e11  # Razón giromagnética (rad/s/T)
const α = 0.1      # Parámetro de damping
const Ms = 1.0     # Magnetización de saturación (normalizada)

# Campo magnético efectivo (Tesla)
H_ext = [0.0, 0.0, 0.1]  # Campo externo en dirección z

# Ecuación de Landau-Lifshitz-Gilbert
function llg!(dm, m, p, t)
    # m es el vector de magnetización normalizado
    # H_eff es el campo efectivo total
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

# Parámetros de tiempo
tspan = (0.0, 1e-9)  # 1 nanosegundo
dt = 1e-12           # paso de tiempo de 1 picosegundo

# Resolver la ecuación diferencial
prob = ODEProblem(llg!, m0, tspan)
sol = solve(prob, Tsit5(), saveat=dt)

# Extraer componentes de magnetización
mx = [u[1] for u in sol.u]
my = [u[2] for u in sol.u]
mz = [u[3] for u in sol.u]
t = sol.t * 1e9  # Convertir a nanosegundos

# Crear animación
println("Generando animación...")
anim = @animate for i in 1:10:length(sol.t)
    # Plot 1: Trayectoria 3D
    p1 = plot3d(mx[1:i], my[1:i], mz[1:i],
                xlabel="mx", ylabel="my", zlabel="mz",
                title="Trayectoria de Magnetización",
                label="m(t)", lw=2, color=:blue,
                xlims=(-1.1, 1.1), ylims=(-1.1, 1.1), zlims=(-1.1, 1.1),
                camera=(30, 30))
    
    # Agregar esfera unitaria
    θ = range(0, 2π, length=50)
    ϕ = range(0, π, length=50)
    x_sphere = [cos(θ)*sin(ϕ) for θ in θ, ϕ in ϕ]
    y_sphere = [sin(θ)*sin(ϕ) for θ in θ, ϕ in ϕ]
    z_sphere = [cos(ϕ) for θ in θ, ϕ in ϕ]
    surface!(x_sphere, y_sphere, z_sphere, alpha=0.1, color=:gray, legend=false)
    
    # Vector actual
    scatter!([mx[i]], [my[i]], [mz[i]], markersize=8, color=:red, label="m actual")
    
    # Plot 2: Componentes vs tiempo
    p2 = plot(t[1:i], mx[1:i], label="mx", lw=2, color=:red,
              xlabel="Tiempo (ns)", ylabel="Componentes de m",
              title="Evolución Temporal", ylims=(-1.1, 1.1))
    plot!(t[1:i], my[1:i], label="my", lw=2, color=:green)
    plot!(t[1:i], mz[1:i], label="mz", lw=2, color=:blue)
    
    # Plot 3: Magnitud (debe ser 1)
    mag = [norm([mx[j], my[j], mz[j]]) for j in 1:i]
    p3 = plot(t[1:i], mag, label="|m|", lw=2, color=:purple,
              xlabel="Tiempo (ns)", ylabel="|m|",
              title="Conservación de Magnitud", ylims=(0.99, 1.01))
    hline!([1.0], label="|m|=1", ls=:dash, color=:black)
    
    # Combinar plots
    plot(p1, p2, p3, layout=(1, 3), size=(1400, 400))
end

# Guardar animación en archivo GIF
output_file = "llg_damping_simulation.gif"
gif(anim, output_file, fps=30)
println("✓ Animación guardada en: $output_file")

# También guardar en formato MP4 si ffmpeg está disponible
try
    mp4(anim, "llg_damping_simulation.mp4", fps=30)
    println("✓ Animación guardada en: llg_damping_simulation.mp4")
catch e
    println("⚠ No se pudo guardar en formato MP4 (requiere ffmpeg)")
end

# Plot final estático
p_final = plot(
    plot3d(mx, my, mz, xlabel="mx", ylabel="my", zlabel="mz",
           title="Trayectoria Completa", label="", lw=2, color=:blue,
           camera=(30, 30)),
    
    plot(t, [mx my mz], label=["mx" "my" "mz"], lw=2,
         xlabel="Tiempo (ns)", ylabel="Componentes",
         title="Evolución Temporal"),
    
    layout=(1, 2), size=(1000, 400)
)

display(p_final)

println("Simulación completada!")
println("Campo efectivo H = $H_ext T")
println("Parámetro de damping α = $α")
println("Magnetización inicial: m₀ = $m0")
println("Magnetización final: m_f = [$(mx[end]), $(my[end]), $(mz[end])]")