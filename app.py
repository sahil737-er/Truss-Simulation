import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

# ---------------------------------------------------------
# 2D Truss Finite Element Model
# ---------------------------------------------------------
st.set_page_config(
    page_title="2D FEM Truss Simulation",
    page_icon="🏗️",
    layout="wide"
)

# Joint coordinates in metres: A, B, C, D
coords = np.array([
    [0.0, 0.0],   # A: pin
    [0.2, 0.3],   # B: ridge
    [0.4, 0.0],   # C: roller
    [0.2, 0.0]    # D: bottom centre
], dtype=float)

# Member connectivity (start joint, end joint)
members = [(0, 1), (1, 2), (0, 3), (3, 2), (1, 3)]
joint_names = ["A (Pin)", "B (Ridge)", "C (Roller)", "D"]

E = 2.0e9       # Young's modulus (Pa)
A = 1.0e-4      # Cross-sectional area (m^2)
ndof = 2 * len(coords)

# Assemble global stiffness matrix
K = np.zeros((ndof, ndof), dtype=float)

for i, j in members:
    dx, dy = coords[j] - coords[i]
    length = np.hypot(dx, dy)
    c, s = dx / length, dy / length

    k = (E * A / length) * np.array([
        [c*c,  c*s, -c*c, -c*s],
        [c*s,  s*s, -c*s, -s*s],
        [-c*c, -c*s, c*c, c*s],
        [-c*s, -s*s, c*s, s*s]
    ], dtype=float)

    dofs = [2*i, 2*i+1, 2*j, 2*j+1]
    K[np.ix_(dofs, dofs)] += k

# A pinned support at A (ux, uy) and a roller at C (uy)
fixed = [0, 1, 2*2 + 1]
free = [d for d in range(ndof) if d not in fixed]
K_ff = K[np.ix_(free, free)]


def solve_truss(fy_load):
    """Solve joint displacements, member axial forces and support reactions."""
    F = np.zeros(ndof, dtype=float)
    F[2*1 + 1] = fy_load  # Vertical load at joint B

    u = np.zeros(ndof, dtype=float)
    u[free] = np.linalg.solve(K_ff, F[free])
    U = u.reshape(-1, 2)

    forces = []
    for i, j in members:
        dx, dy = coords[j] - coords[i]
        length = np.hypot(dx, dy)
        c, s = dx / length, dy / length
        element_dofs = u[[2*i, 2*i+1, 2*j, 2*j+1]]
        axial_extension = np.dot(
            np.array([-c, -s, c, s], dtype=float),
            element_dofs
        )
        forces.append((E * A / length) * axial_extension)

    reactions = K @ u - F
    return U, np.asarray(forces), reactions


def make_truss_figure(fy_val, scale_val, U, forces):
    """Create a fresh Matplotlib figure for Streamlit to render."""
    deformed_coords = coords + scale_val * U

    fig, ax = plt.subplots(figsize=(10, 7))
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")

    # Original, undeformed structure
    for i, j in members:
        ax.plot(
            [coords[i, 0], coords[j, 0]],
            [coords[i, 1], coords[j, 1]],
            linestyle="--", color="#94a3b8",
            linewidth=1.8, zorder=1
        )
    ax.scatter(
        coords[:, 0], coords[:, 1],
        color="#94a3b8", s=45, zorder=3
    )

    # Deformed members and force labels
    for (i, j), force in zip(members, forces):
        if force > 1e-6:
            color = "#2563eb"      # Tension
        elif force < -1e-6:
            color = "#dc2626"      # Compression
        else:
            color = "#64748b"      # Zero force

        x_values = [deformed_coords[i, 0], deformed_coords[j, 0]]
        y_values = [deformed_coords[i, 1], deformed_coords[j, 1]]

        ax.plot(x_values, y_values, color=color, linewidth=3.2, zorder=2)

        mid_x = np.mean(x_values)
        mid_y = np.mean(y_values)
        ax.text(
            mid_x, mid_y, f"{force:+.3f} N",
            fontsize=9, fontweight="bold",
            ha="center", va="center", color=color,
            bbox=dict(
                boxstyle="round,pad=0.2",
                facecolor="white", edgecolor=color, alpha=0.92
            ),
            zorder=4
        )

    # Deformed joints and displacement labels
    ax.scatter(
        deformed_coords[:, 0], deformed_coords[:, 1],
        color="#0f172a", s=70, zorder=5
    )

    for idx, (name, (x, y), (dx, dy)) in enumerate(
        zip(joint_names, deformed_coords, U)
    ):
        offset_y = 0.018 if idx == 1 else -0.028
        ax.text(
            x, y + offset_y,
            f"{name}\n(ux={dx:.2e}, uy={dy:.2e})",
            fontsize=8.5, ha="center", va="center",
            color="#0f172a", zorder=6
        )

    # Applied load arrow at joint B
    bx, by = deformed_coords[1]
    if abs(fy_val) > 1e-9:
        tip_offset = 0.075 if fy_val < 0 else -0.075
        ax.annotate(
            f"Fy = {fy_val:+.1f} N",
            xy=(bx, by),
            xytext=(bx, by + tip_offset),
            arrowprops=dict(
                arrowstyle="->", color="#ea580c", lw=2.5
            ),
            fontsize=9.5, fontweight="bold",
            color="#ea580c", ha="center", zorder=7
        )

    legend_items = [
        Line2D([0], [0], color="#94a3b8", lw=1.8,
               ls="--", label="Undeformed"),
        Line2D([0], [0], color="#2563eb", lw=3.2,
               label="Tension (+N)"),
        Line2D([0], [0], color="#dc2626", lw=3.2,
               label="Compression (-N)"),
        Line2D([0], [0], color="#64748b", lw=3.2,
               label="Zero-Force (0 N)")
    ]
    ax.legend(handles=legend_items, loc="upper right", frameon=True)

    ax.set_title(
        f"2D FEA Truss Simulation | Fy = {fy_val:+.1f} N "
        f"| Deformation Scale = {scale_val:,.0f}x",
        fontsize=12, fontweight="bold", pad=14
    )
    ax.set_xlabel("X Position (m)")
    ax.set_ylabel("Y Position (m)")
    ax.set_aspect("equal", adjustable="box")
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.margins(0.18)

    # Keep the original view when possible, but expand it if deformation
    # moves any joint outside the original plotting window.
    x_min = min(-0.08, float(deformed_coords[:, 0].min()) - 0.08)
    x_max = max(0.50, float(deformed_coords[:, 0].max()) + 0.08)
    y_min = min(-0.14, float(deformed_coords[:, 1].min()) - 0.10)
    y_max = max(0.42, float(deformed_coords[:, 1].max()) + 0.10)
    ax.set_xlim(x_min, x_max)
    ax.set_ylim(y_min, y_max)

    fig.tight_layout()
    return fig


# ---------------------------------------------------------
# Streamlit interface
# ---------------------------------------------------------
st.title("🏗️ 2D Finite Element Truss Simulation")
st.caption(
    "Interactive structural analysis of a 2D truss using the "
    "Direct Stiffness Method."
)

with st.sidebar:
    st.header("Simulation Controls")

    if st.button("↺ Reset simulation", use_container_width=True):
        st.session_state["fy_load"] = -10.0
        st.session_state["deform_scale"] = 5000.0

    fy_load = st.slider(
        "Joint B vertical load (N)",
        min_value=-100.0,
        max_value=100.0,
        value=-10.0,
        step=1.0,
        key="fy_load",
        help="Negative values act downward; positive values act upward."
    )

    deform_scale = st.slider(
        "Deformation scale",
        min_value=1.0,
        max_value=50000.0,
        value=5000.0,
        step=100.0,
        key="deform_scale",
        help="This magnifies the calculated displacement for visualization."
    )

    st.divider()
    st.markdown("**Model properties**")
    st.write(f"Young's modulus: `{E:.2e} Pa`")
    st.write(f"Cross-sectional area: `{A:.2e} m²`")
    st.write(f"Joints: `{len(coords)}`")
    st.write(f"Members: `{len(members)}`")

# Solve and render
try:
    U, forces, reactions = solve_truss(fy_load)
    fig = make_truss_figure(fy_load, deform_scale, U, forces)

    st.subheader("Truss visualization")
    st.pyplot(fig, width="stretch")
    plt.close(fig)

    st.caption(
        "Dashed grey lines show the undeformed geometry. "
        "Blue members are in tension; red members are in compression. "
        "Deformation is magnified by the selected scale."
    )

    st.divider()
    st.subheader("Analysis results")

    max_displacement = float(np.max(np.linalg.norm(U, axis=1)))
    tension_count = int(np.sum(forces > 1e-6))
    compression_count = int(np.sum(forces < -1e-6))
    zero_count = len(forces) - tension_count - compression_count

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Applied load", f"{fy_load:.1f} N")
    c2.metric("Maximum displacement", f"{max_displacement:.3e} m")
    c3.metric("Tension members", str(tension_count))
    c4.metric("Compression members", str(compression_count))

    st.markdown("#### Member axial forces")
    member_rows = []
    for (i, j), force in zip(members, forces):
        if force > 1e-6:
            state = "Tension"
        elif force < -1e-6:
            state = "Compression"
        else:
            state = "Zero force"

        member_rows.append({
            "Member": f"{chr(65+i)}–{chr(65+j)}",
            "Axial force (N)": float(force),
            "State": state
        })

    st.dataframe(
        member_rows,
        use_container_width=True,
        hide_index=True
    )

    st.markdown("#### Joint displacements")
    displacement_rows = []
    for name, (ux, uy) in zip(["A", "B", "C", "D"], U):
        displacement_rows.append({
            "Joint": name,
            "X displacement (m)": float(ux),
            "Y displacement (m)": float(uy),
            "Resultant (m)": float(np.hypot(ux, uy))
        })

    st.dataframe(
        displacement_rows,
        use_container_width=True,
        hide_index=True
    )

    st.markdown("#### Support reactions")
    reaction_rows = [
        {"Support": "A – Horizontal", "Reaction (N)": float(reactions[0])},
        {"Support": "A – Vertical", "Reaction (N)": float(reactions[1])},
        {"Support": "C – Vertical", "Reaction (N)": float(reactions[5])}
    ]
    st.dataframe(
        reaction_rows,
        use_container_width=True,
        hide_index=True
    )

    st.info(
        "Engineering note: this is a linear-elastic, small-displacement "
        "truss model. The deformation scale changes only the drawing, "
        "not the calculated structural response."
    )

except np.linalg.LinAlgError:
    st.error(
        "The stiffness matrix could not be solved. Check the truss "
        "geometry, supports, and member connectivity."
    )
