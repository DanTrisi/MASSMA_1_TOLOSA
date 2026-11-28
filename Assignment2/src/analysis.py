"""Assignment 2 - Interpolation and measured positions (Sinumerik trace).

Reads the two CNC traces (with and without material removal), transforms the
measured positions from machine to piece coordinates, splits the contour into
its trajectories and compares the measured feed velocity in X and Y with the
theoretical one.

Run from this folder:  python analysis.py
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
PLOTS = ROOT / "plots"
RES = ROOT / "results"

# ---------------------------------------------------------------- parameters
D_NOM = 4.0          # mm, nominal tool diameter (FR_2T_D4)
D_TAB = 4.070        # mm, diameter in the tool table of the machine
L_TOOL = 184.970     # mm, tool length in the tool table
Z_TEETH = 3          # teeth (tool table and statement)
FZ = 0.05            # mm/tooth
VC = 80.0            # m/min
G55 = np.array([-279.872, -272.170, -374.244])   # mm, work offset X Y Z
DT = 0.004           # s, IPO sampling time of the trace

RUNS = {
    "milling": ("5ASM26_milling.csv", "With machining"),
    "air": ("5ASM26_No_material_Removal.csv", "Without machining"),
}

# contour as machined (the cycle runs the programmed contour backward)
# each element: (kind, start, end, centre)
CONTOUR = [
    ("line", (-50, 0), (-30, 0), None),
    ("arc", (-30, 0), (-20, -10), (-20, 0)),     # counter-clockwise, R = 10
    ("line", (-20, -10), (-20, 10), None),
    ("line", (-20, 10), (-10, 10), None),
    ("line", (-10, 10), (10, 0), None),
    ("line", (10, 0), (-10, -20), None),
    ("line", (-10, -20), (-40, -20), None),
]

COL = {"milling": "#2a78d6", "air": "#eb6834", "th": "#222222", "x": "#2a78d6", "y": "#1baf7a"}


def spindle_speed(d: float) -> float:
    return 1000 * VC / (np.pi * d)


def feed_velocity(d: float) -> float:
    return FZ * Z_TEETH * spindle_speed(d)


F_NOM = feed_velocity(D_NOM)
F_CNC = feed_velocity(D_TAB)


def style() -> None:
    plt.rcParams.update({
        "figure.dpi": 110, "savefig.dpi": 200, "font.size": 9,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.edgecolor": "#8a8a85", "axes.grid": True, "grid.color": "#e2e2df",
        "grid.linewidth": 0.6, "lines.linewidth": 1.3, "legend.frameon": False,
        "legend.fontsize": 8,
    })


def save(fig, name: str) -> None:
    PLOTS.mkdir(exist_ok=True)
    fig.tight_layout()
    fig.savefig(PLOTS / f"{name}.pdf")
    fig.savefig(PLOTS / f"{name}.png")
    plt.close(fig)


# ---------------------------------------------------------------- data
def load(fname: str) -> pd.DataFrame:
    d = pd.read_csv(DATA / fname, skiprows=10).iloc[:, :8]
    d.columns = ["t", "xp_cmd", "yp_cmd", "zp_cmd", "xm", "ym", "zm", "P"]
    d = d.apply(pd.to_numeric, errors="coerce").dropna().reset_index(drop=True)
    # machine -> piece coordinates (G55 + tool length on Z)
    d["x"] = d.xm - G55[0]
    d["y"] = d.ym - G55[1]
    d["z"] = d.zm - G55[2] - L_TOOL
    for a in "xyz":   # velocity in mm/min, central differences
        d["v" + a] = np.gradient(d[a].to_numpy(), DT) * 60
    d["vxy"] = np.hypot(d.vx, d.vy)
    return d


def segment_index(d: pd.DataFrame) -> np.ndarray:
    """Index of the trajectory (0..6) for every sample at Z=-2, -1 elsewhere.

    The programmed position signal holds the end point of the active block,
    so it changes when the CNC starts a new trajectory."""
    idx = np.full(len(d), -1)
    on = ((d.z < -1.9) & (d.zp_cmd < -1.9)).to_numpy()
    tgt = d[["xp_cmd", "yp_cmd"]].to_numpy()
    for k, c in enumerate(CONTOUR):
        e = np.array(c[2], float)
        idx[on & np.all(np.abs(tgt - e) < 1e-6, axis=1)] = k
    return idx


def theoretical_v(k: int, x: np.ndarray, y: np.ndarray, f: float):
    kind, s, e, c = CONTOUR[k]
    if kind == "line":
        dx, dy = e[0] - s[0], e[1] - s[1]
        ln = np.hypot(dx, dy)
        return np.full_like(x, f * dx / ln), np.full_like(x, f * dy / ln)
    th = np.arctan2(y - c[1], x - c[0])          # counter-clockwise arc
    return -f * np.sin(th), f * np.cos(th)


def path_deviation(k: int, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Distance of the measured point from the theoretical trajectory [mm]."""
    kind, s, e, c = CONTOUR[k]
    if kind == "line":
        s, e = np.array(s, float), np.array(e, float)
        u = (e - s) / np.linalg.norm(e - s)
        return -(x - s[0]) * u[1] + (y - s[1]) * u[0]
    return np.hypot(x - c[0], y - c[1]) - 10.0


def segment_table(d: pd.DataFrame) -> list[dict]:
    idx = segment_index(d)
    rows = []
    for k, (kind, s, e, c) in enumerate(CONTOUR):
        sel = np.nonzero(idx == k)[0]
        t0, t1 = float(d.t[sel[0]]), float(d.t[sel[-1]])
        # steady state: feed reached (|v| > 98 % of F), first/last 0.05 s removed
        st = sel[(d.vxy[sel] > 0.98 * F_CNC).to_numpy()
                 & (d.t[sel] > t0 + 0.05).to_numpy() & (d.t[sel] < t1 - 0.05).to_numpy()]
        x, y = d.x[st].to_numpy(), d.y[st].to_numpy()
        vxt, vyt = theoretical_v(k, x, y, F_CNC)
        vx, vy = d.vx[st].to_numpy(), d.vy[st].to_numpy()
        row = dict(k=k + 1, kind=kind, start=s, end=e, t0=t0, t1=t1, duration=t1 - t0,
                   n_steady=int(len(st)))
        if kind == "line":
            ln = float(np.hypot(e[0] - s[0], e[1] - s[1]))
            row.update(length=ln, vx_th=float(vxt[0]), vy_th=float(vyt[0]),
                       vx_meas=float(vx.mean()), vy_meas=float(vy.mean()))
            for a, vt, vm in (("x", vxt[0], vx), ("y", vyt[0], vy)):
                row[f"err_{a}"] = float((vm.mean() - vt) / abs(vt) * 100) if abs(vt) > 1 else None
        else:
            ln = np.pi * 10 / 2
            tarc = ln / F_CNC
            row.update(length=ln, vx_th=10 / tarc, vy_th=-10 / tarc, vx_meas=None, vy_meas=None)
            # point by point error, referred to the feed F
            row["err_x"] = float(np.mean(vx - vxt) / F_CNC * 100)
            row["err_y"] = float(np.mean(vy - vyt) / F_CNC * 100)
        row["t_th"] = ln / F_CNC * 60
        row["v_meas"] = float(d.vxy[st].mean())
        row["err_v"] = (row["v_meas"] - F_CNC) / F_CNC * 100
        row["dev_max"] = float(np.max(np.abs(path_deviation(k, x, y))))
        row["P_mean"] = float(d.P[sel].mean())
        rows.append(row)
    return rows


# ---------------------------------------------------------------- plots
def ideal_path(n=60):
    pts = []
    for kind, s, e, c in CONTOUR:
        if kind == "line":
            pts += [s, e]
        else:
            th = np.linspace(np.pi, 1.5 * np.pi, n)
            pts += list(zip(c[0] + 10 * np.cos(th), c[1] + 10 * np.sin(th)))
    return np.array(pts, float)


def plot_paths(runs):
    fig, axs = plt.subplots(1, 2, figsize=(10, 4.2))
    for r, (d, lab) in runs.items():
        axs[0].plot(d.xm, d.ym, color=COL[r], label=lab, lw=1.0, ls="-" if r == "milling" else "--")
    axs[0].plot(G55[0], G55[1], "k+", ms=10)
    axs[0].annotate("G55 origin", (G55[0], G55[1]), xytext=(6, 6), textcoords="offset points")
    axs[0].set(xlabel="X machine [mm]", ylabel="Y machine [mm]", title="Measured positions, machine coordinates")
    axs[0].set_aspect("equal", adjustable="datalim")
    axs[0].legend(loc="lower left")
    p = ideal_path()
    axs[1].plot(p[:, 0], p[:, 1], color=COL["th"], lw=4, alpha=0.2, label="Programmed contour")
    for r, (d, lab) in runs.items():
        m = (d.z < -1.9).to_numpy()
        axs[1].plot(d.x[m], d.y[m], color=COL[r], lw=1.0, ls="-" if r == "milling" else "--", label=lab)
    for k, (kind, s, e, c) in enumerate(CONTOUR):
        mx, my = (s[0] + e[0]) / 2, (s[1] + e[1]) / 2
        if kind == "arc":
            mx, my = -20 + 10 * np.cos(1.25 * np.pi), 10 * np.sin(1.25 * np.pi)
        axs[1].annotate(f"T{k+1}", (mx, my), xytext=(3, 3), textcoords="offset points", fontsize=9)
    axs[1].plot(-50, 0, "ko", ms=4)
    axs[1].annotate("start", (-50, 0), xytext=(-6, 6), textcoords="offset points")
    axs[1].set(xlabel="X piece [mm]", ylabel="Y piece [mm]", title="Measured path at Z = -2 mm, piece coordinates")
    axs[1].set_aspect("equal", adjustable="datalim")
    axs[1].legend(loc="upper left", fontsize=7)
    save(fig, "paths")


def plot_velocity(runs):
    fig, axs = plt.subplots(2, 1, figsize=(10, 5.8), sharey=True)
    for ax, (r, (d, lab)) in zip(axs, runs.items()):
        idx = segment_index(d)
        on = np.nonzero(idx >= 0)[0]
        t0 = d.t[on[0]]
        tt = d.t - t0
        m = ((tt > -1) & (tt < d.t[on[-1]] - t0 + 0.3)).to_numpy()
        vxt = np.full(len(d), np.nan)
        vyt = np.full(len(d), np.nan)
        for k in range(len(CONTOUR)):
            s = idx == k
            vxt[s], vyt[s] = theoretical_v(k, d.x[s].to_numpy(), d.y[s].to_numpy(), F_CNC)
        ax.plot(tt[m], d.vx[m], color=COL["x"], label="$V_x$ measured")
        ax.plot(tt[m], d.vy[m], color=COL["y"], label="$V_y$ measured")
        ax.plot(tt[m], vxt[m], color=COL["th"], lw=0.9, ls=":", label="theoretical")
        ax.plot(tt[m], vyt[m], color=COL["th"], lw=0.9, ls=":")
        for k in range(len(CONTOUR)):
            s = np.nonzero(idx == k)[0]
            ax.annotate(f"T{k+1}", ((d.t[s[0]] + d.t[s[-1]]) / 2 - t0, 1.0),
                        xycoords=("data", "axes fraction"), ha="center", va="top", fontsize=9)
            ax.axvline(d.t[s[0]] - t0, color="#b0b0ab", lw=0.6)
        ax.set(ylabel="Velocity [mm/min]", title=lab)
        ax.set_ylim(-1100, 1200)
    axs[-1].set_xlabel("Time from the start of trajectory T1 [s]")
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.01))
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(PLOTS / "velocity_xy.pdf")
    fig.savefig(PLOTS / "velocity_xy.png")
    plt.close(fig)


def corner_deviation(d: pd.DataFrame) -> float:
    """Largest distance [mm] of the measured path (Z=-2, inside the contour,
    corners included) from the nearest element of the programmed contour."""
    idx = segment_index(d)
    on = idx >= 0
    x, y = d.x[on].to_numpy(), d.y[on].to_numpy()
    dist = np.full(len(x), np.inf)
    for k, (kind, s, e, c) in enumerate(CONTOUR):
        if kind == "line":
            s, e = np.array(s, float), np.array(e, float)
            u = e - s
            tpar = np.clip(((x - s[0]) * u[0] + (y - s[1]) * u[1]) / (u @ u), 0, 1)
            dk = np.hypot(x - s[0] - tpar * u[0], y - s[1] - tpar * u[1])
        else:
            th = np.arctan2(y - c[1], x - c[0]) % (2 * np.pi)
            inside = (th >= np.pi) & (th <= 1.5 * np.pi)
            dk = np.where(inside, np.abs(np.hypot(x - c[0], y - c[1]) - 10), np.inf)
        dist = np.minimum(dist, dk)
    return float(dist.max())


def plot_errors(tables):
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.2))
    w = 0.38
    for j, a in enumerate("xy"):
        ax = axs[j]
        for i, r in enumerate(("milling", "air")):
            vals = [row[f"err_{a}"] if row[f"err_{a}"] is not None else np.nan for row in tables[r]]
            ax.bar(np.arange(1, 8) + (i - 0.5) * w, vals, w, color=COL[r], label=RUNS[r][1])
        ax.axhline(0, color="k", lw=0.6)
        ax.set_xlim(0.4, 7.6)
        ax.set_xticks(range(1, 8), [f"T{k}" for k in range(1, 8)])
        ax.set(ylabel="Error [%]", title=f"Percent error of the feed velocity in {a.upper()}")
    axs[0].legend(loc="lower left")
    save(fig, "errors")


# ---------------------------------------------------------------- output
def fmt(v, nd=2):
    if v is None:
        return "--"
    return f"{v:+.{nd}f}".replace("-0.00", "0.00").replace("+0.00", "0.00")


def write_tex(tables, extra):
    RES.mkdir(exist_ok=True)
    lines = []
    for row in tables["air"]:
        s, e = row["start"], row["end"]
        kind = "line" if row["kind"] == "line" else "arc"
        vx = f"{row['vx_th']:.1f}" if row["kind"] == "line" else f"$0 \\rightarrow {F_CNC:.1f}$"
        vy = f"{row['vy_th']:.1f}" if row["kind"] == "line" else f"$-{F_CNC:.1f} \\rightarrow 0$"
        lines.append(f"T{row['k']} & ({s[0]}, {s[1]}) & ({e[0]}, {e[1]}) & {kind} & {row['length']:.2f} & "
                     f"{vx} & {vy} & {row['t_th']:.2f} \\\\")
    (RES / "trajectories_rows.tex").write_text("\n".join(lines) + "\n")
    lines = []
    for rm, ra in zip(tables["milling"], tables["air"]):
        lines.append(f"T{rm['k']} & {fmt(rm['err_x'])} & {fmt(ra['err_x'])} & "
                     f"{fmt(rm['err_y'])} & {fmt(ra['err_y'])} & "
                     f"{rm['dev_max']*1000:.0f} & {ra['dev_max']*1000:.0f} & "
                     f"{rm['duration']:.2f} & {ra['duration']:.2f} & {rm['t_th']:.2f} \\\\")
    (RES / "errors_rows.tex").write_text("\n".join(lines) + "\n")
    mac = {
        "Nnom": f"{spindle_speed(D_NOM):.0f}", "Ntab": f"{spindle_speed(D_TAB):.0f}",
        "Fnom": f"{F_NOM:.1f}", "Fcnc": f"{F_CNC:.1f}", "Ftwo": f"{FZ*2*spindle_speed(D_TAB):.0f}",
        "FnomErr": f"{(F_CNC-F_NOM)/F_NOM*100:.1f}",
        "Tth": f"{sum(row['t_th'] for row in tables['air']):.2f}",
    }
    for r, tab in tables.items():
        tag = "Mill" if r == "milling" else "Air"
        mac[f"Ttot{tag}"] = f"{tab[-1]['t1'] - tab[0]['t0']:.2f}"
        mac[f"Pmean{tag}"] = f"{np.mean([row['P_mean'] for row in tab]):.0f}"
        mac[f"DevMax{tag}"] = f"{max(row['dev_max'] for row in tab)*1000:.0f}"
        errs = [abs(row[f"err_{a}"]) for row in tab if row["kind"] == "line"
                for a in "xy" if row[f"err_{a}"] is not None]
        mac[f"ErrMax{tag}"] = f"{max(errs):.2f}"
    # spindle power on T2..T6 (tool fully inside the block in the milling run)
    pm = np.mean([row["P_mean"] for row in tables["milling"][1:6]])
    pa = np.mean([row["P_mean"] for row in tables["air"][1:6]])
    mrr = 2.0 * D_TAB * F_CNC / 60          # mm^3/s, slot ap = 2 mm, ae = D
    mac.update(PcutMill=f"{pm:.0f}", PcutAir=f"{pa:.0f}", dP=f"{pm - pa:.0f}",
               MRR=f"{mrr:.0f}", Kc=f"{(pm - pa) / mrr * 1000:.0f}")
    mac.update(extra)
    (RES / "macros.tex").write_text("".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in mac.items()))
    (RES / "tables.json").write_text(json.dumps(tables, indent=1))
    return mac


def start_milling(d: pd.DataFrame) -> dict:
    """Feed override used by the operator at the start of the cut (milling run)."""
    out = {}
    pl = d[(d.z < 4.95) & (d.z > -1.95) & (d.xp_cmd == -50) & (d.zp_cmd == -2)]
    vz = -pl.vz
    out["VzA"] = f"{vz[pl.z > 4.6].median():.1f}"
    out["VzB"] = f"{vz[(pl.z < 4.2) & (pl.z > 0.2)].median():.1f}"
    out["VzC"] = f"{vz[pl.z < -0.2].median():.1f}"
    s1 = d[(d.z < -1.9) & (d.xp_cmd == -30) & (d.x < -48.7)]
    out["VxSlow"] = f"{s1.vx[s1.vx > 10].median():.1f}"
    stop = d[(d.z < -1.9) & (d.xp_cmd == -30) & (d.vxy.abs() < 1) & (d.x > -49.9)]
    out["Tstop"] = f"{len(stop)*DT:.1f}"
    out["Xstop"] = f"{stop.x.mean():.2f}"
    out["TplungeMill"] = f"{len(pl)*DT:.1f}"
    for key in ("VzA", "VzB", "VzC", "VxSlow"):
        out[key + "Pct"] = f"{float(out[key]) / F_CNC * 100:.0f}"
    return out


def plunge_air(d: pd.DataFrame) -> dict:
    pl = d[(d.z < 4.95) & (d.z > -1.95) & (d.zp_cmd == -2)]
    return {"VzAir": f"{(-pl.vz[(pl.z < 3) & (pl.z > -1)]).median():.1f}",
            "TplungeAir": f"{len(pl)*DT:.1f}"}


def main():
    style()
    runs = {r: (load(f), lab) for r, (f, lab) in RUNS.items()}
    tables = {r: segment_table(d) for r, (d, _) in runs.items()}
    extra = start_milling(runs["milling"][0]) | plunge_air(runs["air"][0])
    # check of the transformation: at rest the measured position in piece
    # coordinates must be equal to the programmed position
    RES.mkdir(exist_ok=True)
    chk = {}
    for r, (d, _) in runs.items():
        i = d.index[0]
        print(r, "start: machine", d.loc[i, ["xm", "ym", "zm"]].round(3).to_list(), "-> piece",
              d.loc[i, ["x", "y", "z"]].round(3).to_list(),
              "| programmed", d.loc[i, ["xp_cmd", "yp_cmd", "zp_cmd"]].round(3).to_list())
        chk[r] = d.loc[i, ["xm", "ym", "zm", "x", "y", "z", "xp_cmd", "yp_cmd", "zp_cmd"]].round(3).to_list()
    (RES / "start_check.json").write_text(json.dumps(chk))
    plot_paths(runs)
    plot_velocity(runs)
    for r, (d, _) in runs.items():
        extra["DevCorner" + ("Mill" if r == "milling" else "Air")] = f"{corner_deviation(d)*1000:.0f}"
    plot_errors(tables)
    mac = write_tex(tables, extra)
    for k, v in mac.items():
        print(f"{k:12s} {v}")
    for r, tab in tables.items():
        print(r)
        for row in tab:
            print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in row.items()
                   if k not in ("start", "end")})


if __name__ == "__main__":
    main()
