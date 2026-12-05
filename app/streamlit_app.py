"""Interactive front end for the 2D TMz FDTD solver.

Run from the project folder:  streamlit run app/streamlit_app.py

Layout only: the physics lives in the tested ``fdtd`` package and the UI logic
in ``fdtd.explorer`` / ``fdtd.scenarios``.
"""

from __future__ import annotations

import io
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402
from matplotlib import colormaps  # noqa: E402
from PIL import Image  # noqa: E402

from fdtd import HAVE_CPP, scenarios  # noqa: E402
from fdtd.explorer import (  # noqa: E402
    DEFAULTS,
    PRESETS,
    grid_size,
    result_npz,
    rt_csv,
    simulate,
    steps_for,
    validate_params,
)
from fdtd.plotting import plot_rt  # noqa: E402
from fdtd.validation import CHECKS, run_validation  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
FIRST_PRESET = next(iter(PRESETS))

st.set_page_config(page_title="FDTD Electromagnetic Solver", page_icon="📡", layout="wide")
st.markdown(
    """<style>
    .block-container {padding-top: 1.6rem;}
    div[data-testid="stMetricValue"] {font-size: 1.4rem;}
    </style>""",
    unsafe_allow_html=True,
)

# ------------------------------------------------------------------ state
for k, v in {**DEFAULTS, **PRESETS[FIRST_PRESET]}.items():
    st.session_state.setdefault(k, v)
st.session_state.setdefault("preset", FIRST_PRESET)


def apply_preset() -> None:
    """Copy the chosen preset into the widget state."""
    for k, v in {**DEFAULTS, **PRESETS[st.session_state["preset"]]}.items():
        st.session_state[k] = v


SCENE_LABEL = {
    "cylinder": "Dielectric cylinder (TFSF plane wave)",
    "point": "Point source",
    "double_slit": "Double slit (conducting screen)",
    "waveguide": "Slab waveguide",
    "interface": "Glass interface (plane wave)",
}

# ---------------------------------------------------------------- sidebar
with st.sidebar:
    st.header("Scene")
    st.selectbox(
        "Preset",
        list(PRESETS),
        key="preset",
        on_change=apply_preset,
        help="Load a ready-made scene. Every parameter can be changed afterwards.",
    )
    st.selectbox("Geometry", list(SCENE_LABEL), format_func=SCENE_LABEL.get, key="scene")
    scene = st.session_state["scene"]
    if scene in ("cylinder", "waveguide", "interface"):
        st.slider("Refractive index n", 1.0, 3.5, step=0.05, key="n_obj")
    if scene == "cylinder":
        st.slider("Cylinder radius [λ]", 0.1, 2.0, step=0.05, key="radius_wl")
    if scene == "double_slit":
        st.slider("Slit width [λ]", 0.2, 2.0, step=0.1, key="slit_width_wl")
        st.slider("Slit separation [λ]", 0.5, 4.0, step=0.1, key="slit_sep_wl")
    if scene == "waveguide":
        st.slider("Core width [λ]", 0.2, 2.0, step=0.05, key="core_wl")

    st.header("Source & grid")
    st.slider("Vacuum wavelength λ [nm]", 300, 2000, step=10, key="wavelength_nm")
    st.radio(
        "Waveform",
        ["cw", "pulse"],
        format_func={"cw": "continuous wave", "pulse": "Gaussian pulse"}.get,
        key="pulse",
        horizontal=True,
    )
    st.slider("Cells per wavelength", 8, 60, key="cells_per_wl")
    st.slider("Domain width [λ]", 2.0, 16.0, step=0.5, key="width_wl")
    st.slider("Domain height [λ]", 2.0, 16.0, step=0.5, key="height_wl")
    st.slider("Duration [optical periods]", 5.0, 80.0, step=1.0, key="duration_periods")
    st.slider("Courant number S", 0.1, 1.0, step=0.05, key="courant")

    st.header("Boundaries & solver")
    st.selectbox(
        "Absorbing boundary",
        ["cpml", "sponge", "pec"],
        format_func={"cpml": "CPML", "sponge": "graded sponge", "pec": "none (PEC walls)"}.get,
        key="boundary",
    )
    if st.session_state["boundary"] != "pec":
        st.slider("Layer thickness [cells]", 4, 24, key="cpml_cells")
    st.selectbox(
        "Back end",
        ["auto", "cpp", "numpy"] if HAVE_CPP else ["numpy"],
        format_func={"auto": "auto", "cpp": "C++ / OpenMP", "numpy": "NumPy"}.get,
        key="backend",
    )
    st.slider("Snapshots", 4, 60, key="frames")

params = {k: st.session_state[k] for k in DEFAULTS}

st.title("📡 2D TMz FDTD electromagnetic solver")
st.caption(
    "Yee scheme · CPML absorbing boundaries · TFSF plane waves · C++17/pybind11 core "
    f"({'built' if HAVE_CPP else 'not built: NumPy fallback'}) · validated against Fresnel, "
    "transfer-matrix, cavity-mode and Mie-series solutions."
)

tab_sb, tab_rt, tab_val, tab_res, tab_theory = st.tabs(
    ["Field sandbox", "R / T spectra", "Validation", "Benchmark results", "Theory"]
)


def _gif(frames: np.ndarray, eps: np.ndarray, clip: float, scale: int = 2) -> bytes:
    """Animated GIF of Ez snapshots (RdBu colormap, material outline darkened)."""
    cmap = colormaps["RdBu_r"]
    edge = np.zeros(eps.shape, bool)
    if np.ptp(eps) > 0:
        mid = 0.5 * (eps.min() + eps.max())
        inside = eps > mid
        edge[1:, :] |= inside[1:, :] != inside[:-1, :]
        edge[:, 1:] |= inside[:, 1:] != inside[:, :-1]
    imgs = []
    for f in frames:
        rgb = (cmap(np.clip(0.5 + 0.5 * f / clip, 0, 1))[..., :3] * 255).astype(np.uint8)
        rgb[edge] = (20, 20, 20)
        im = Image.fromarray(np.flipud(np.transpose(rgb, (1, 0, 2))))
        imgs.append(im.resize((im.width * scale, im.height * scale), Image.NEAREST))
    buf = io.BytesIO()
    imgs[0].save(buf, format="GIF", save_all=True, append_images=imgs[1:], duration=90, loop=0)
    return buf.getvalue()


# ---------------------------------------------------------------- sandbox
with tab_sb:
    errors = validate_params(params)
    nx, ny, dx = grid_size(params)
    c = st.columns(4)
    c[0].metric("Grid (incl. layers)", f"{nx} × {ny}")
    c[1].metric("Cell size Δx", f"{dx * 1e9:.1f} nm")
    c[2].metric("Time steps", f"{steps_for(params):,}")
    c[3].metric("Cell updates", f"{nx * ny * steps_for(params) / 1e6:.0f} M")
    for e in errors:
        st.error(e)
    run = st.button("▶ Run simulation", type="primary", key="run_sandbox", disabled=bool(errors))
    if run:
        bar = st.progress(0.0, text="time-stepping …")
        res = simulate(params, progress=lambda f: bar.progress(min(f, 1.0), text="time-stepping …"))
        bar.empty()
        st.session_state["sandbox"] = (dict(params), res)
    if "sandbox" in st.session_state:
        used, res = st.session_state["sandbox"]
        if used != params:
            st.info("Parameters changed since this run: press **Run simulation** to update.")
        m = st.columns(5)
        m[0].metric("Runtime", f"{res.wall_time:.2f} s")
        m[1].metric("Throughput", f"{res.mcups:.0f} Mcell/s")
        m[2].metric("Back end", res.backend)
        m[3].metric("Steps", f"{res.steps:,}")
        m[4].metric("Final time", f"{res.times_fs[-1]:.1f} fs")

        clip = float(np.percentile(np.abs(res.frames[-max(1, len(res.frames) // 3) :]), 99.5))
        clip = clip or 1.0
        k = st.slider(
            "Snapshot",
            1,
            len(res.frames),
            len(res.frames),
            key="frame_idx",
            help="Ez at the stored time steps",
        )
        fig, axs = plt.subplots(1, 2, figsize=(14, 5.2), constrained_layout=True)
        ext = res.extent_um
        im = axs[0].imshow(
            res.frames[k - 1].T,
            origin="lower",
            extent=ext,
            cmap="RdBu_r",
            vmin=-clip,
            vmax=clip,
            interpolation="bilinear",
        )
        axs[0].set_title(f"Ez at t = {res.times_fs[k - 1]:.1f} fs")
        fig.colorbar(im, ax=axs[0], shrink=0.85)
        im2 = axs[1].imshow(
            res.amplitude.T, origin="lower", extent=ext, cmap="magma", interpolation="bilinear"
        )
        axs[1].set_title(
            "|Ez(f₀)| steady state (DFT, last third)"
            if used["pulse"] == "cw"
            else "|Ez(f₀)| (DFT of the whole pulse)"
        )
        fig.colorbar(im2, ax=axs[1], shrink=0.85)
        xg = (np.arange(res.nx) + 0.5) * res.dx * 1e6
        yg = (np.arange(res.ny) + 0.5) * res.dx * 1e6
        for a in axs:
            if np.ptp(res.eps_r) > 0:
                a.contour(
                    xg,
                    yg,
                    res.eps_r.T,
                    levels=[0.5 * (res.eps_r.min() + res.eps_r.max())],
                    colors="k",
                    linewidths=0.8,
                )
            if res.sigma.max() > 1e6:
                a.contour(
                    xg,
                    yg,
                    (res.sigma > 1e6).T.astype(float),
                    levels=[0.5],
                    colors="#444",
                    linewidths=0.8,
                )
            if res.tfsf_box is not None:
                i0, i1, j0, j1 = (v * res.dx * 1e6 for v in res.tfsf_box)
                a.add_patch(
                    plt.Rectangle(
                        (i0, j0), i1 - i0, j1 - j0, fill=False, ls=":", lw=1.0, ec="#1a7f37"
                    )
                )
            if res.pml:
                L = res.pml * res.dx * 1e6
                a.add_patch(
                    plt.Rectangle(
                        (L, L),
                        ext[1] - 2 * L,
                        ext[3] - 2 * L,
                        fill=False,
                        ls="--",
                        lw=0.8,
                        ec="#57606a",
                    )
                )
            a.set_xlabel("x [µm]")
            a.set_ylabel("y [µm]")
        st.pyplot(fig)
        plt.close(fig)
        notes = ["grey dashed: inner face of the absorbing layer"] if res.pml else []
        if res.tfsf_box is not None:
            notes.append(
                "green dotted: TFSF boundary: total field inside, **scattered field only** "
                "outside (the jump across it is expected)"
            )
        if notes:
            st.caption(" · ".join(notes))

        left, right = st.columns([1.1, 1])
        with left:
            fig, ax = plt.subplots(figsize=(7, 3), constrained_layout=True)
            ax.plot(res.probe_t_fs, res.probe_ez, lw=1, color="#1f6feb")
            ax.set_xlabel("t [fs]")
            ax.set_ylabel("Ez at probe")
            ax.set_title("Probe time trace")
            ax.grid(alpha=0.3)
            st.pyplot(fig)
            plt.close(fig)
        with right:
            if st.toggle("Show animation (GIF)", key="show_gif"):
                st.image(_gif(res.frames, res.eps_r, clip), caption="Ez(t), all snapshots")
        st.download_button(
            "⬇ Snapshots, amplitude map and probe (NPZ)",
            result_npz(res),
            "fdtd_sandbox.npz",
            "application/octet-stream",
            key="dl_npz",
        )

# ----------------------------------------------------------------- R / T
with tab_rt:
    st.markdown(
        "Normal-incidence reflection and transmission of a layer stack, measured with "
        "flux monitors and compared with the **Fresnel** formula (single interface) or the "
        "**transfer-matrix method** (layers)."
    )
    a, b, cc, d = st.columns(4)
    n_in = a.number_input("n incident", 1.0, 4.0, 1.0, 0.05, key="rt_n_in")
    n_out = b.number_input("n substrate", 1.0, 4.0, 1.5, 0.05, key="rt_n_out")
    lam0 = cc.number_input("centre λ₀ [nm]", 300.0, 3000.0, 1000.0, 10.0, key="rt_lam")
    cpw = d.select_slider("cells per λ₀", [20, 40, 80, 160], 40, key="rt_cpw")
    n_layers = st.radio("Layers", [0, 1, 2, 3], horizontal=True, key="rt_nlayers")
    layers = []
    for i in range(n_layers):
        x, y = st.columns(2)
        n_i = x.number_input(
            f"layer {i + 1} index", 1.0, 4.0, [1.38, 2.3, 1.46][i], 0.01, key=f"rt_n{i}"
        )
        d_i = y.number_input(
            f"layer {i + 1} thickness [nm]",
            1.0,
            2000.0,
            float(round(lam0 / (4 * n_i), 1)),
            1.0,
            key=f"rt_d{i}",
        )
        layers.append((n_i, d_i * 1e-9))
    if st.button("▶ Compute R and T", type="primary", key="run_rt"):
        with st.spinner("two FDTD runs (reference + structure) …"):
            r = scenarios.layered_rt(
                layers=layers,
                n_in=n_in,
                n_out=n_out,
                wavelength0=lam0 * 1e-9,
                dx=lam0 * 1e-9 / cpw,
            )
        st.session_state["rt"] = r
    if "rt" in st.session_state:
        r = st.session_state["rt"]
        m = st.columns(4)
        m[0].metric("max |R − R_ref|", f"{r.max_abs_err_R:.2e}")
        m[1].metric("max |T − T_ref|", f"{r.max_abs_err_T:.2e}")
        m[2].metric("max |R + T − 1|", f"{r.max_energy_err:.1e}")
        m[3].metric("Steps / runtime", f"{r.steps:,} / {r.wall_time:.2f} s")
        fig = plot_rt(r, title="FDTD vs analytic")
        st.pyplot(fig)
        plt.close(fig)
        st.download_button(
            "⬇ Spectrum (CSV)", rt_csv(r), "rt_spectrum.csv", "text/csv", key="dl_rt"
        )

# ------------------------------------------------------------ validation
with tab_val:
    st.markdown(
        f"Runs {len(CHECKS)} checks against closed-form or exact-discrete results "
        "(a few seconds with the C++ back end). Tolerances are the manual's acceptance "
        "criteria where it gives one."
    )
    if st.button("▶ Run validation suite", key="run_validation", type="primary"):
        bar = st.progress(0.0)
        st.session_state["validation"] = [
            r.as_dict()
            for r in run_validation(
                progress=lambda k, name: bar.progress(k / len(CHECKS), text=f"{name} …")
            )
        ]
        bar.empty()
    if "validation" in st.session_state:
        df = pd.DataFrame(st.session_state["validation"])
        st.metric("Checks passed", f"{int(df.passed.sum())} / {len(df)}")
        df["status"] = np.where(df.passed, "✅ pass", "❌ fail")
        st.dataframe(
            df[
                ["status", "name", "reference", "metric", "value", "tolerance", "runtime_s"]
            ].style.format({"value": "{:.2e}", "tolerance": "{:.0e}", "runtime_s": "{:.2f}"}),
            hide_index=True,
            width="stretch",
        )

# --------------------------------------------------------------- results
with tab_res:
    bm = RESULTS / "benchmark" / "metrics.json"
    if bm.exists():
        mm = json.loads(bm.read_text())["metrics"]
        c = st.columns(4)
        c[0].metric("Manual benchmark grid", f"{mm['nx']} × {mm['ny']}")
        c[1].metric("max |R − 0.04|", f"{mm['max_abs_err_R']:.2e}", "limit 5e-3", delta_color="off")
        c[2].metric(
            "max |R + T − 1|",
            f"{mm['max_abs_R_plus_T_minus_1']:.1e}",
            "limit 2e-2",
            delta_color="off",
        )
        c[3].metric("Runtime (2 runs)", f"{mm['wall_time_s']:.2f} s")
    figs = [
        ("benchmark/rt.png", "Manual benchmark: n = 1 → 1.5 interface, 400 × 200 grid"),
        ("refinement/refinement.png", "Grid refinement: second-order convergence"),
        ("boundaries/angle_wavelength.png", "Absorbing boundaries: CPML vs sponge vs PEC"),
        ("boundaries/thickness.png", "Reflection versus layer thickness"),
        ("mie/mie.png", "Dielectric cylinder vs the Mie series"),
        ("cavity/cavity.png", "PEC cavity eigenfrequencies"),
        ("dispersion/dispersion.png", "Numerical dispersion and anisotropy"),
        ("performance/throughput.png", "NumPy vs C++/OpenMP throughput"),
    ]
    shown = 0
    for rel, caption in figs:
        p = RESULTS / rel
        if p.exists():
            st.subheader(caption)
            st.image(str(p), width="stretch")
            shown += 1
    if not shown:
        st.info("No stored results yet. Run `make results` to generate them.")

# ---------------------------------------------------------------- theory
with tab_theory:
    st.markdown("**Maxwell's equations, TMz polarisation** (fields Ez, Hx, Hy; ∂/∂z = 0):")
    st.latex(
        r"\mu_0\frac{\partial H_x}{\partial t}=-\frac{\partial E_z}{\partial y},\qquad"
        r"\mu_0\frac{\partial H_y}{\partial t}=\frac{\partial E_z}{\partial x},\qquad"
        r"\varepsilon\frac{\partial E_z}{\partial t}+\sigma E_z="
        r"\frac{\partial H_y}{\partial x}-\frac{\partial H_x}{\partial y}-J_z"
    )
    st.markdown("**Yee leapfrog update** (E at integer, H at half-integer steps):")
    st.latex(
        r"E_z^{n+1}=\frac{1-\frac{\sigma\Delta t}{2\varepsilon}}{1+\frac{\sigma\Delta t}"
        r"{2\varepsilon}}E_z^{n}+\frac{\Delta t/\varepsilon}{1+\frac{\sigma\Delta t}"
        r"{2\varepsilon}}\left(\frac{H_y^{n+\frac12}\big|_{i+\frac12}-H_y^{n+\frac12}"
        r"\big|_{i-\frac12}}{\Delta x}-\frac{H_x^{n+\frac12}\big|_{j+\frac12}-"
        r"H_x^{n+\frac12}\big|_{j-\frac12}}{\Delta y}\right)"
    )
    st.markdown("**Courant stability limit** and **numerical dispersion relation**:")
    st.latex(
        r"\Delta t\le\frac{1}{c\sqrt{\Delta x^{-2}+\Delta y^{-2}}},\qquad"
        r"\left[\frac{\sin(\omega\Delta t/2)}{c\,\Delta t}\right]^2="
        r"\left[\frac{\sin(k_x\Delta x/2)}{\Delta x}\right]^2+"
        r"\left[\frac{\sin(k_y\Delta y/2)}{\Delta y}\right]^2"
    )
    st.markdown("**CPML** (complex-frequency-shifted stretching, recursive convolution):")
    st.latex(
        r"s_u=\kappa_u+\frac{\sigma_u}{\alpha_u+i\omega\varepsilon_0},\quad"
        r"\psi^{n+1}=b\,\psi^{n}+c\,\partial_u F,\quad b=e^{-(\sigma/\kappa+\alpha)\Delta t/"
        r"\varepsilon_0},\quad c=\frac{\sigma\,(b-1)}{\sigma\kappa+\kappa^2\alpha}"
    )
    st.markdown("**Fresnel** reflectance and **Mie** series for the cylinder (TMz):")
    st.latex(
        r"R=\left(\frac{n_1-n_2}{n_1+n_2}\right)^2,\qquad "
        r"E_z^{\rm scat}=\sum_n i^n a_n H_n^{(1)}(k\rho)e^{in\phi},\quad "
        r"a_n=\frac{mJ_n(x)J_n'(mx)-J_n'(x)J_n(mx)}{H_n^{(1)\prime}(x)J_n(mx)-"
        r"mH_n^{(1)}(x)J_n'(mx)}"
    )
    st.markdown(
        "Full derivations, the validation evidence and every number in this app are in the "
        "project [README](https://github.com/CommonCapital) and `docs/report.md`."
    )
