import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.widgets import Slider, Button

# Joint coordinates in metres: A, B, C, D
coords = np.array([
    [0.0, 0.0],    # A: pin
    [0.2, 0.3],    # B: ridge
    [0.4, 0.0],    # C: roller
    [0.2, 0.0]     # D: bottom centre
], dtype=float)

# Member connectivity (start joint, end joint)
members = [(0, 1), (1, 2), (0, 3), (3, 2), (1, 3)]

E = 2.0e9          # assumed Young's modulus, Pa
A = 1.0e-4         # 10 mm x 10 mm section, m^2
ndof = 2 * len(coords)
K = np.zeros((ndof, ndof), dtype=float)

for i, j in members:
    dx, dy = coords[j] - coords[i]
    L = np.hypot(dx, dy)
    c, s = dx / L, dy / L
    k = (E * A / L) * np.array([
        [c * c,  c * s, -c * c, -c * s],
        [c * s,  s * s, -c * s, -s * s],
        [-c * c, -c * s,  c * c,  c * s],
        [-c * s, -s * s,  c * s,  s * s]
    ], dtype=float)
    dofs = [2 * i, 2 * i + 1, 2 * j, 2 * j + 1]
    K[np.ix_(dofs, dofs)] += k

fixed = [0, 1, 2 * 2 + 1]
free = [d for d in range(ndof) if d not in fixed]
K_ff = K[np.ix_(free, free)]


def solve_truss(fy_load):
    F = np.zeros(ndof, dtype=float)
    F[2 * 1 + 1] = fy_load  # vertical load (N) at joint B (index 1)

    u = np.zeros(ndof, dtype=float)
    u[free] = np.linalg.solve(K_ff, F[free])
    U = u.reshape(-1, 2)

    forces = []
    for i, j in members:
        dx, dy = coords[j] - coords[i]
        L = np.hypot(dx, dy)
        c, s = dx / L, dy / L
        axial_extension = np.dot(
            np.array([-c, -s, c, s], dtype=float),
            u[[2 * i, 2 * i + 1, 2 * j, 2 * j + 1]]
        )
        force = (E * A / L) * axial_extension
        forces.append(force)

    return U, forces


def print_results(fy_load, U, forces):
    print(f"\n--- Fy at Joint B = {fy_load:.2f} N ---")
    print("Joint displacements (m):\n", U)
    for (i, j), force in zip(members, forces):
        print(f"Member {i}-{j}: {force:.3f} N")


# Initial default values
init_fy = -10.0
init_scale = 5000.0
U, forces = solve_truss(init_fy)
print_results(init_fy, U, forces)

fig, ax = plt.subplots(figsize=(9.5, 7))
plt.subplots_adjust(bottom=0.26)

# Plot undeformed truss once
for i, j in members:
    ax.plot(
        [coords[i, 0], coords[j, 0]],
        [coords[i, 1], coords[j, 1]],
        linestyle='--', color='#94a3b8', linewidth=1.8, zorder=1
    )
ax.scatter(coords[:, 0], coords[:, 1], color='#94a3b8', s=45, zorder=3)

# Dynamic plot artists
member_lines = []
force_labels = []
for _ in members:
    line, = ax.plot([], [], linewidth=3.2, zorder=2)
    txt = ax.text(
        0, 0, "", fontsize=9, fontweight='bold', ha='center', va='center',
        bbox=dict(boxstyle='round,pad=0.2', facecolor='white', alpha=0.9),
        zorder=4
    )
    member_lines.append(line)
    force_labels.append(txt)

deformed_pts = ax.scatter([], [], color='#0f172a', s=70, zorder=5)
joint_names = ['A (Pin)', 'B (Ridge)', 'C (Roller)', 'D']
joint_labels = [
    ax.text(0, 0, "", fontsize=8.5, ha='center', va='center', color='#0f172a', zorder=6)
    for _ in joint_names
]

load_arrow = ax.annotate(
    "", xy=(0, 0), xytext=(0, 0),
    arrowprops=dict(arrowstyle='->', color='#ea580c', lw=2.5),
    fontsize=9.5, fontweight='bold', color='#ea580c', ha='center', zorder=6
)


def update_plot(fy_val, scale_val):
    U_cur, forces_cur = solve_truss(fy_val)
    deformed_coords = coords + scale_val * U_cur

    for line, txt, (i, j), force in zip(member_lines, force_labels, members, forces_cur):
        if force > 1e-6:
            color = '#2563eb'   # Tension
        elif force < -1e-6:
            color = '#dc2626'   # Compression
        else:
            color = '#64748b'   # Zero-force

        line.set_data([deformed_coords[i, 0], deformed_coords[j, 0]],
                      [deformed_coords[i, 1], deformed_coords[j, 1]])
        line.set_color(color)

        mid_x = 0.5 * (deformed_coords[i, 0] + deformed_coords[j, 0])
        mid_y = 0.5 * (deformed_coords[i, 1] + deformed_coords[j, 1])
        txt.set_position((mid_x, mid_y))
        txt.set_text(f"{force:+.3f} N")
        txt.set_color(color)
        txt.get_bbox_patch().set_edgecolor(color)

    deformed_pts.set_offsets(deformed_coords)

    for idx, (name, (x, y), (dx, dy)) in enumerate(zip(joint_names, deformed_coords, U_cur)):
        offset_y = 0.018 if idx == 1 else -0.028
        joint_labels[idx].set_position((x, y + offset_y))
        joint_labels[idx].set_text(f"{name}\n(ux={dx:.2e}, uy={dy:.2e})")

    bx, by = deformed_coords[1]
    load_arrow.xy = (bx, by)
    if abs(fy_val) > 1e-9:
        tip_offset = 0.075 if fy_val < 0 else -0.075
        load_arrow.set_position((bx, by + tip_offset))
        load_arrow.set_text(f"Fy = {fy_val:+.1f} N")
        load_arrow.set_visible(True)
    else:
        load_arrow.set_visible(False)

    ax.set_title(
        f"2D FEA Truss Simulation | Fy = {fy_val:+.1f} N | Scale = {int(scale_val):,}x",
        fontsize=11.5, fontweight='bold'
    )
    fig.canvas.draw_idle()


update_plot(init_fy, init_scale)

# Legend & axes setup
legend_items = [
    Line2D([0], [0], color='#94a3b8', lw=1.8, ls='--', label='Undeformed'),
    Line2D([0], [0], color='#2563eb', lw=3.2, label='Tension (+N)'),
    Line2D([0], [0], color='#dc2626', lw=3.2, label='Compression (-N)'),
    Line2D([0], [0], color='#64748b', lw=3.2, label='Zero-Force (0 N)'),
]
ax.legend(handles=legend_items, loc='upper right', frameon=True)
ax.set_xlabel("X Position (m)")
ax.set_ylabel("Y Position (m)")
ax.set_aspect('equal')
ax.set_xlim(-0.08, 0.50)
ax.set_ylim(-0.14, 0.42)
ax.grid(True, linestyle=':', alpha=0.6)

# Sliders for Fy and Deformation Scale
ax_fy = plt.axes([0.18, 0.12, 0.62, 0.035])
ax_scale = plt.axes([0.18, 0.06, 0.62, 0.035])
ax_reset = plt.axes([0.83, 0.06, 0.11, 0.095])

slider_fy = Slider(ax_fy, "Joint B Fy (N)", valmin=-100.0, valmax=100.0, valinit=init_fy, valstep=1.0)
slider_scale = Slider(ax_scale, "Deform Scale", valmin=1.0, valmax=50000.0, valinit=init_scale, valstep=100.0)
reset_btn = Button(ax_reset, "Reset")


def on_change(_val):
    update_plot(slider_fy.val, slider_scale.val)


def on_fy_release(_event):
    U_cur, forces_cur = solve_truss(slider_fy.val)
    print_results(slider_fy.val, U_cur, forces_cur)


def on_reset(_event):
    slider_fy.reset()
    slider_scale.reset()
    U_cur, forces_cur = solve_truss(init_fy)
    print_results(init_fy, U_cur, forces_cur)


slider_fy.on_changed(on_change)
slider_scale.on_changed(on_change)
slider_fy.on_changed(lambda _v: None)
ax_fy.figure.canvas.mpl_connect("button_release_event", lambda ev: on_fy_release(ev) if ev.inaxes == ax_fy else None)
reset_btn.on_clicked(on_reset)

plt.show()