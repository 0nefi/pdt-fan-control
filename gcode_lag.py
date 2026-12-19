# ------------------------------------------------------------
# Matches the video and the CSV log to the layers in the G-code
# Video is linked to the log with the recording clock (rec_synk.py),
# and the G-code time with anchor layers. Data per layer go to Excel.
# Run: python gcode_lag.py
# ------------------------------------------------------------


import os
import sys
import json
import time
import datetime as dt

import numpy as np
import pandas as pd
import cv2
from matplotlib.figure import Figure

HER = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HER)
import rec_synk as rs
import gcode_lesing as gl
from plot_intervaller import fmt_tid, sett_tidsakse
from tre_videoer import Video

ANTALL_PUNKTER = 3
LISTEFIL = os.path.join(HER, "forsok_lag.csv")
OPPSETTFIL = os.path.join(HER, "lag_oppsett.json")
NAN = float("nan")
satt, _tall, FARGER, PUNKTFARGER = rs.satt, rs._tall, rs.FARGER, rs.PUNKTFARGER
STANDARD_KOLONNER = ["kryss_temp", "control_temp", "fan_pwm"]


_GCODE = {}


# ------------------------------------------------------------
# Layer table from the G-code
# ------------------------------------------------------------
# Layer number, height and start/end time
def gcode_lag(sti, fremdrift=None):
    if not sti or not os.path.exists(sti):
        return None
    mt = os.path.getmtime(sti)
    if sti in _GCODE and _GCODE[sti][0] == mt:
        return _GCODE[sti][1]
    lager = sti + ".lag.csv"
    df = None
    if os.path.exists(lager) and os.path.getmtime(lager) >= mt:
        try:
            df = pd.read_csv(lager, sep=";")
        except Exception:
            df = None
    if df is None:
        g = gl.les_gcode(sti, fremdrift)
        df = pd.DataFrame(g["lag"])
        try:
            df.to_csv(lager, sep=";", index=False)
        except Exception:
            pass
    _GCODE[sti] = (mt, df)
    return df


# Text (layer number or height) -> layer number
def tolk_lag(tekst, lagtab):
    t = str(tekst).strip().lower().replace(",", ".")
    if not t or lagtab is None or not len(lagtab):
        return None
    try:
        if "mm" in t or t.startswith("z"):
            z = float(t.replace("mm", "").replace("z", "").strip())
            i = int(np.searchsorted(lagtab["z"].to_numpy(float), z - 1e-6))
            return int(lagtab["nr"].iloc[min(i, len(lagtab) - 1)])
        nr = int(float(t))
        return nr if 1 <= nr <= len(lagtab) else None
    except ValueError:
        return None


# ------------------------------------------------------------
# One print: video, log and G-code time
# ------------------------------------------------------------
class ForsokLag(rs.Forsok):

    def __init__(self, navn, datafil, videofil="", kommentar="", forskyvning=NAN, gcode="", ankre=None):
        super().__init__(navn, datafil, videofil, None, kommentar, forskyvning)
        self.gcode = gcode or ""
        self.ankre = sorted(ankre or [])

    def lagtab(self):
        return gcode_lag(self.gcode)

    def _par(self):
        lt = self.lagtab()
        if lt is None or not self.ankre:
            return None
        ts = lt["t_start"].to_numpy(float)
        par = sorted((ts[nr - 1], t) for nr, t in self.ankre if 1 <= nr <= len(ts))
        return (np.array([p[0] for p in par]), np.array([p[1] for p in par])) if par else None

    def tid_for_beregnet(self, te):
        p = self._par()
        if p is None:
            return NAN
        e, t = p
        if len(e) == 1:
            return t[0] + (te - e[0])
        if te <= e[0]:
            return t[0] + (te - e[0]) * (t[1] - t[0]) / max(e[1] - e[0], 1e-9)
        if te >= e[-1]:
            return t[-1] + (te - e[-1]) * (t[-1] - t[-2]) / max(e[-1] - e[-2], 1e-9)
        return float(np.interp(te, e, t))

    def beregnet_for_tid(self, tid):
        p = self._par()
        if p is None:
            return NAN
        e, t = p
        if len(e) == 1:
            return e[0] + (tid - t[0])
        if tid <= t[0]:
            return e[0] + (tid - t[0]) * (e[1] - e[0]) / max(t[1] - t[0], 1e-9)
        if tid >= t[-1]:
            return e[-1] + (tid - t[-1]) * (e[-1] - e[-2]) / max(t[-1] - t[-2], 1e-9)
        return float(np.interp(tid, t, e))

    # Log time when a layer starts
    def tid_for_lag(self, nr, andel=0.0):
        lt = self.lagtab()
        if lt is None or not (1 <= nr <= len(lt)):
            return NAN
        r = lt.iloc[nr - 1]
        return self.tid_for_beregnet(r["t_start"] + andel * (r["t_slutt"] - r["t_start"]))

    # Layer at a given log time
    def lag_ved_tid(self, tid):
        lt = self.lagtab()
        te = self.beregnet_for_tid(tid)
        if lt is None or not satt(te):
            return None, NAN
        ts = lt["t_start"].to_numpy(float)
        i = int(np.searchsorted(ts, te, side="right")) - 1
        if i < 0:
            return None, NAN
        i = min(i, len(ts) - 1)
        varighet = lt["t_slutt"].iloc[i] - ts[i]
        return int(lt["nr"].iloc[i]), (te - ts[i]) / varighet if varighet > 0 else 0.0

    def tempo_tekst(self):
        p = self._par()
        if p is None:
            return "ingen ankre"
        e, t = p
        if len(e) < 2:
            return f"1 anker (lag {self.ankre[0][0]}) – sett gjerne ett til høyt oppe for å få tempoet"
        biter = [f"{(t[i + 1] - t[i]) / max(e[i + 1] - e[i], 1e-9):.3f}" for i in range(len(e) - 1)]
        return f"{len(e)} ankre – faktisk/beregnet tid: " + " / ".join(biter)


# ------------------------------------------------------------
# Saving and loading
# ------------------------------------------------------------
def ankre_til_tekst(ankre):
    return "|".join(f"{nr}@{t:.3f}" for nr, t in ankre)


def ankre_fra_tekst(tekst):
    ut = []
    for bit in str(tekst or "").split("|"):
        if "@" in bit:
            nr, t = bit.split("@", 1)
            try:
                ut.append((int(nr), float(t)))
            except ValueError:
                pass
    return ut


def les_liste(fil=LISTEFIL):
    if not os.path.exists(fil):
        for gammel in ("forsok_rec.csv", "forsok.csv"):
            g = os.path.join(HER, gammel)
            if os.path.exists(g):
                d = pd.read_csv(g, sep=";", dtype=str, keep_default_na=False, encoding="utf-8-sig")
                return [ForsokLag(r["navn"], rs.absolutt(r["datafil"]), rs.absolutt(r.get("videofil", "")),
                                  forskyvning=_tall(r.get("forskyvning_s", ""))) for _, r in d.iterrows()]
        return []
    d = pd.read_csv(fil, sep=";", dtype=str, keep_default_na=False, encoding="utf-8-sig")
    return [ForsokLag(r["navn"], rs.absolutt(r["datafil"]), rs.absolutt(r.get("videofil", "")),
                      r.get("kommentar", ""), _tall(r.get("forskyvning_s", "")),
                      rs.absolutt(r.get("gcode", "")), ankre_fra_tekst(r.get("ankre", ""))) for _, r in d.iterrows()]


def lagre_liste(liste, fil=LISTEFIL):
    pd.DataFrame([dict(navn=f.navn, datafil=rs.relativ(f.datafil), videofil=rs.relativ(f.videofil),
                       forskyvning_s=f"{f.forskyvning:.3f}" if satt(f.forskyvning) else "",
                       gcode=rs.relativ(f.gcode), ankre=ankre_til_tekst(f.ankre), kommentar=f.kommentar)
                  for f in liste],
                 columns=["navn", "datafil", "videofil", "forskyvning_s", "gcode", "ankre", "kommentar"]
                 ).to_csv(fil, sep=";", index=False, encoding="utf-8-sig")


# ------------------------------------------------------------
# Data extraction and export
# ------------------------------------------------------------
# Data from the chosen layers in every print
def trekk_ut(forsok, punkter, kolonner):
    rader, stat, hoppet = [], [], []
    for f in forsok:
        lt = f.lagtab()
        if lt is None:
            hoppet.append(f"{f.navn}: mangler G-kode")
            continue
        if not f.ankre:
            hoppet.append(f"{f.navn}: mangler anker")
            continue
        df, t = f.data()
        for pnr, pnavn, lagtekst, antall in punkter:
            n0 = tolk_lag(lagtekst, lt)
            if n0 is None:
                hoppet.append(f"{f.navn}: {pnavn} – fant ikke lag «{lagtekst}»")
                continue
            n1 = min(n0 + antall, len(lt) + 1)
            t0 = f.tid_for_lag(n0)
            t1 = f.tid_for_lag(n1) if n1 <= len(lt) else f.tid_for_lag(len(lt), 1.0)
            m = (t >= t0) & (t < t1)
            lagnr = np.array([f.lag_ved_tid(x) for x in t[m]], dtype=object)
            lag_float = np.array([(a + b) if a is not None else np.nan for a, b in lagnr], float)
            d = pd.DataFrame({"forsok": f.navn, "punkt": pnavn, "lag_fra": n0, "lag_til": n1 - 1,
                              "z_mm": float(lt["z"].iloc[n0 - 1]),
                              "t_etter_lagstart_s": np.round(t[m] - t0, 3), "lag": np.round(lag_float, 4),
                              "tid_s": t[m], "rec_s": np.round(t[m] + f.forskyvning, 3) if satt(f.forskyvning) else np.nan})
            for k in kolonner:
                d[k] = pd.to_numeric(df.loc[m, k], errors="coerce").to_numpy() if k in df.columns else np.nan
            rader.append(d)
            for k in kolonner:
                y = d[k].dropna()
                stat.append(dict(punkt=pnavn, lag=f"{n0}–{n1 - 1}" if n1 - 1 > n0 else str(n0),
                                 z_mm=float(lt["z"].iloc[n0 - 1]), kolonne=k, forsok=f.navn,
                                 lagstart_tid_s=round(t0, 3), varighet_s=round(t1 - t0, 2), n=len(y),
                                 snitt=y.mean() if len(y) else np.nan, sd=y.std() if len(y) > 1 else np.nan,
                                 min=y.min() if len(y) else np.nan, maks=y.max() if len(y) else np.nan))
    data = pd.concat(rader, ignore_index=True) if rader else pd.DataFrame()
    stat = pd.DataFrame(stat)
    if len(stat):
        rep = (stat.groupby(["punkt", "lag", "z_mm", "kolonne"], sort=False)
               .agg(antall_forsok=("snitt", "count"), snitt_av_snitt=("snitt", "mean"),
                    sd_mellom_forsok=("snitt", "std"), lavest_snitt=("snitt", "min"),
                    hoyest_snitt=("snitt", "max"), snitt_varighet_s=("varighet_s", "mean"))
               .reset_index())
        rep["spenn"] = rep["hoyest_snitt"] - rep["lavest_snitt"]
        rep["cv_pst"] = 100 * rep["sd_mellom_forsok"] / rep["snitt_av_snitt"].abs()
    else:
        rep = pd.DataFrame()
    return data, stat, rep, hoppet


# Writes the extracted data to Excel
def eksporter_excel(sti, forsok, punkter, kolonner, data, stat, rep):
    oppsett = pd.DataFrame([dict(forsok=f.navn, datafil=f.datafil, videofil=f.videofil, gcode=f.gcode,
                                 rec_minus_tid_s=f.forskyvning if satt(f.forskyvning) else None,
                                 ankre="; ".join(f"lag {n} @ tid_s {t:.2f}" for n, t in f.ankre),
                                 tempo=f.tempo_tekst()) for f in forsok])
    info = pd.DataFrame({"felt": ["Laget", "Kolonner", "Tid"] + [f"Punkt: {n}" for _, n, _, _ in punkter],
                         "verdi": [dt.datetime.now().strftime("%Y-%m-%d %H:%M"), ", ".join(kolonner),
                                   "t_etter_lagstart_s = tid_s − lagets starttid; lag = lagnr + andel av laget"]
                         + [f"lag/Z {lt}, {a} lag" for _, _, lt, a in punkter]})
    brukt = set()
    with pd.ExcelWriter(sti) as w:
        info.to_excel(w, sheet_name="Oppsett", index=False)
        oppsett.to_excel(w, sheet_name="Oppsett", index=False, startrow=len(info) + 2)
        brukt.add("Oppsett")
        if len(rep):
            rep.round(3).to_excel(w, sheet_name=rs.arknavn("Repeterbarhet", brukt), index=False)
        if len(stat):
            stat.round(3).to_excel(w, sheet_name=rs.arknavn("Statistikk", brukt), index=False)
        if len(data):
            for p in data["punkt"].drop_duplicates():
                data[data["punkt"] == p].to_excel(w, sheet_name=rs.arknavn(p, brukt), index=False)


# Plots the prints against each other
def tegn_sammenligning(fig, data, punkter, kolonner, navn, xakse="tid"):
    fig.clear()
    pn = [n for _, n, _, _ in punkter if len(data) and (data["punkt"] == n).any()]
    if not pn or not kolonner:
        ax = fig.add_subplot(111)
        ax.text(0.5, 0.5, "Ingen data – sjekk G-kode, ankre og punkter", ha="center", va="center")
        ax.set_axis_off()
        return
    akser = fig.subplots(len(kolonner), len(pn), squeeze=False, sharey="row")
    for r, k in enumerate(kolonner):
        for c, p in enumerate(pn):
            ax = akser[r][c]
            for i, n in enumerate(navn):
                d = data[(data["forsok"] == n) & (data["punkt"] == p)]
                if len(d):
                    x = d["t_etter_lagstart_s"] if xakse == "tid" else d["lag"]
                    ax.plot(x, d[k], lw=1.0, color=FARGER[i % len(FARGER)], label=n)
            ax.grid(alpha=0.3)
            if r == len(kolonner) - 1:
                ax.set_xlabel("sekunder etter lagstart" if xakse == "tid" else "lag (lagnr + andel)")
            else:
                ax.tick_params(labelbottom=False)
            if r == 0:
                d0 = data[data["punkt"] == p].iloc[0]
                lagtekst = f"lag {d0['lag_fra']}" + (f"–{d0['lag_til']}" if d0["lag_til"] > d0["lag_fra"] else "")
                ax.set_title(f"{p}\n{lagtekst}, Z = {d0['z_mm']:.2f} mm", fontsize=9)
            if c == 0:
                ax.set_ylabel(k)
    akser[0][0].legend(fontsize=8, loc="best")


# ------------------------------------------------------------
# User interface
# ------------------------------------------------------------
def start():
    import tkinter as tk
    from tkinter import ttk, filedialog, messagebox, simpledialog
    from PIL import Image, ImageTk
    from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
    import threading
    import queue

    rot = tk.Tk()
    rot.title("G-kode-lag – video og data matchet med lagene i den slicede fila")
    rot.geometry("1500x940")
    rot.minsize(1150, 700)

    oppsett = {}
    if os.path.exists(OPPSETTFIL):
        try:
            oppsett = json.load(open(OPPSETTFIL, encoding="utf-8"))
        except Exception:
            oppsett = {}

    S = dict(liste=les_liste(), aktiv=None, video=None, t=0.0, maks=1.0, fps=25.0, spiller=False, sist=None,
             jobb=None, foto=None, fra_glider=False, ax=None, markor=None, bg=None)

    panel = ttk.Frame(rot, padding=8)
    panel.pack(side=tk.LEFT, fill=tk.Y)
    ttk.Label(panel, text="Forsøk", font=("TkDefaultFont", 10, "bold")).pack(anchor="w")
    tre = ttk.Treeview(panel, columns=("navn", "ankre", "rec", "gcode"), show="headings", height=6,
                       selectmode="extended")
    for c, tekst, b in (("navn", "Navn", 130), ("ankre", "Ankre", 60), ("rec", "REC", 45), ("gcode", "G-kode", 90)):
        tre.heading(c, text=tekst)
        tre.column(c, width=b, anchor="w" if c in ("navn", "gcode") else "center")
    tre.pack(fill=tk.X)
    rad = ttk.Frame(panel)
    rad.pack(fill=tk.X, pady=(2, 0))
    ttk.Button(rad, text="Legg til forsøk …", command=lambda: legg_til()).pack(side=tk.LEFT, expand=True, fill=tk.X)
    ttk.Button(rad, text="Gi navn", command=lambda: gi_navn()).pack(side=tk.LEFT, padx=2)
    ttk.Button(rad, text="Fjern", command=lambda: fjern()).pack(side=tk.LEFT)
    ttk.Button(panel, text="G-kode for valgte forsøk …", command=lambda: velg_gcode()).pack(fill=tk.X, pady=(4, 0))
    ttk.Button(panel, text="Les REC-klokka i videoene …", command=lambda: les_rec()).pack(fill=tk.X, pady=(2, 0))
    gcode_info = tk.StringVar()
    ttk.Label(panel, textvariable=gcode_info, foreground="gray", wraplength=330, justify=tk.LEFT).pack(anchor="w")

    ttk.Separator(panel).pack(fill=tk.X, pady=6)
    ttk.Label(panel, text="Punkter (likt for alle forsøk)", font=("TkDefaultFont", 10, "bold")).pack(anchor="w")
    pg = ttk.Frame(panel)
    pg.pack(fill=tk.X)
    for c, tekst in enumerate(("", "Navn", "Lag eller Z", "Antall lag")):
        ttk.Label(pg, text=tekst).grid(row=0, column=c, sticky="w")
    lagrede = oppsett.get("punkter", [])
    p_navn, p_lag, p_ant = [], [], []
    for i in range(ANTALL_PUNKTER):
        l = lagrede[i] if i < len(lagrede) else {}
        tk.Label(pg, text=f"P{i + 1}", fg="white", bg=PUNKTFARGER[i], width=3).grid(row=i + 1, column=0, padx=(0, 4), pady=1)
        nv, lv, av = (tk.StringVar(value=l.get("navn", f"Punkt {i + 1}")), tk.StringVar(value=l.get("lag", "")),
                      tk.StringVar(value=str(l.get("antall", 1))))
        ttk.Entry(pg, textvariable=nv, width=14).grid(row=i + 1, column=1, sticky="ew", padx=(0, 4))
        ttk.Entry(pg, textvariable=lv, width=10).grid(row=i + 1, column=2, sticky="ew", padx=(0, 4))
        ttk.Spinbox(pg, textvariable=av, from_=1, to=50, width=4).grid(row=i + 1, column=3)
        p_navn.append(nv)
        p_lag.append(lv)
        p_ant.append(av)
        for var in (lv, av):
            var.trace_add("write", lambda *a: rot.after_idle(tegn_graf) if S["aktiv"] else None)
    ttk.Label(panel, text="Lag: f.eks. 145 – eller høyde: 29 mm", foreground="gray").pack(anchor="w")

    ttk.Label(panel, text="Kolonner (Ctrl-klikk for flere)").pack(anchor="w", pady=(6, 0))
    kol_liste = tk.Listbox(panel, selectmode=tk.EXTENDED, height=6, exportselection=False)
    kol_liste.pack(fill=tk.X)
    kol_liste.bind("<<ListboxSelect>>", lambda e: tegn_graf())
    xrad = ttk.Frame(panel)
    xrad.pack(fill=tk.X, pady=(4, 0))
    ttk.Label(xrad, text="X-akse i plott:").pack(side=tk.LEFT)
    xakse = tk.StringVar(value=oppsett.get("xakse", "tid"))
    ttk.Radiobutton(xrad, text="tid etter lagstart", variable=xakse, value="tid").pack(side=tk.LEFT)
    ttk.Radiobutton(xrad, text="lag", variable=xakse, value="lag").pack(side=tk.LEFT)

    ttk.Button(panel, text="Plot sammenligning", command=lambda: plot_sammenligning()).pack(fill=tk.X, pady=(6, 2))
    ttk.Button(panel, text="Eksporter Excel …", command=lambda: eksporter()).pack(fill=tk.X, pady=2)
    vrad = ttk.Frame(panel)
    vrad.pack(fill=tk.X, pady=2)
    ttk.Button(vrad, text="Videoer side om side, start på", command=lambda: side_om_side()).pack(
        side=tk.LEFT, expand=True, fill=tk.X)
    synk_var = tk.StringVar(value="P1")
    ttk.Combobox(vrad, textvariable=synk_var, width=4, state="readonly",
                 values=[f"P{i + 1}" for i in range(ANTALL_PUNKTER)]).pack(side=tk.LEFT, padx=(4, 0))
    info = tk.StringVar()
    ttk.Label(panel, textvariable=info, foreground="gray", wraplength=330, justify=tk.LEFT).pack(anchor="w", pady=4)

    hoyre = ttk.Frame(rot)
    hoyre.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
    kontroll = ttk.Frame(hoyre, padding=(4, 4))
    kontroll.pack(side=tk.BOTTOM, fill=tk.X)
    synkrad = ttk.Frame(hoyre, padding=(4, 0))
    synkrad.pack(side=tk.BOTTOM, fill=tk.X)
    statusrad = ttk.Frame(hoyre, padding=(4, 2))
    statusrad.pack(side=tk.BOTTOM, fill=tk.X)
    lagrad = ttk.Frame(hoyre, padding=(4, 2))
    lagrad.pack(side=tk.BOTTOM, fill=tk.X)
    deler = tk.PanedWindow(hoyre, orient=tk.VERTICAL, sashwidth=6, sashrelief=tk.RAISED)
    deler.pack(side=tk.TOP, fill=tk.BOTH, expand=True)
    video_lb = tk.Label(deler, bg="black", fg="gray", text="Velg et forsøk i listen")
    graf_rom = ttk.Frame(deler)
    deler.add(video_lb, stretch="always", minsize=150)
    deler.add(graf_rom, stretch="always", minsize=150)
    rot.after(300, lambda: deler.sash_place(0, 0, int(deler.winfo_height() * 0.6)))
    fig = Figure(figsize=(9, 3), dpi=100, layout="constrained")
    lerret = FigureCanvasTkAgg(fig, master=graf_rom)
    lerret.get_tk_widget().pack(fill=tk.BOTH, expand=True)

    ttk.Button(lagrad, text="◀ forrige lag", command=lambda: hopp_lag(-1)).pack(side=tk.LEFT)
    ttk.Button(lagrad, text="neste lag ▶", command=lambda: hopp_lag(+1)).pack(side=tk.LEFT, padx=(2, 8))
    ttk.Label(lagrad, text="Gå til lag/Z").pack(side=tk.LEFT)
    gaa_var = tk.StringVar()
    gaa_felt = ttk.Entry(lagrad, textvariable=gaa_var, width=8)
    gaa_felt.pack(side=tk.LEFT, padx=2)
    gaa_felt.bind("<Return>", lambda e: gaa_til_lag())
    ttk.Button(lagrad, text="Gå", width=4, command=lambda: gaa_til_lag()).pack(side=tk.LEFT)
    ttk.Separator(lagrad, orient=tk.VERTICAL).pack(side=tk.LEFT, fill=tk.Y, padx=10)
    ttk.Label(lagrad, text="⚓ Lag").pack(side=tk.LEFT)
    anker_var = tk.StringVar(value="1")
    ttk.Entry(lagrad, textvariable=anker_var, width=6).pack(side=tk.LEFT, padx=2)
    tk.Button(lagrad, text="starter her – sett anker", bg="#333", fg="white", relief=tk.FLAT, padx=8,
              command=lambda: sett_anker()).pack(side=tk.LEFT)
    ttk.Button(lagrad, text="Fjern anker …", command=lambda: fjern_anker()).pack(side=tk.LEFT, padx=6)
    for i in range(ANTALL_PUNKTER):
        ttk.Button(lagrad, text=f"→ P{i + 1}", width=5, command=lambda i=i: gaa_til_punkt(i)).pack(side=tk.LEFT, padx=1)

    posisjon = tk.StringVar()
    ttk.Label(statusrad, textvariable=posisjon, font=("TkDefaultFont", 10, "bold")).pack(side=tk.LEFT)

    ttk.Label(synkrad, text="Synk video:  REC − tid_s =").pack(side=tk.LEFT)
    for d in (-1, -0.1):
        ttk.Button(synkrad, text=f"{d:+g}", width=5, command=lambda d=d: juster_forskyvning(d)).pack(side=tk.LEFT)
    forsk_var = tk.StringVar()
    forsk_felt = ttk.Entry(synkrad, textvariable=forsk_var, width=8, justify="center")
    forsk_felt.pack(side=tk.LEFT, padx=2)
    forsk_felt.bind("<Return>", lambda e: (sett_forskyvning(_tall(forsk_var.get())) if satt(_tall(forsk_var.get())) else None))
    for d in (0.1, 1):
        ttk.Button(synkrad, text=f"{d:+g}", width=5, command=lambda d=d: juster_forskyvning(d)).pack(side=tk.LEFT)
    ttk.Label(synkrad, text="s").pack(side=tk.LEFT, padx=(2, 8))
    tempo = tk.StringVar()
    ttk.Label(synkrad, textvariable=tempo, foreground="gray").pack(side=tk.LEFT, padx=8)

    def knapp(tekst, cmd, bredde=4):
        ttk.Button(kontroll, text=tekst, width=bredde, command=cmd).pack(side=tk.LEFT, padx=1)

    knapp("⏮", lambda: sett_t(0))
    knapp("−10 s", lambda: sett_t(S["t"] - 10), 6)
    knapp("−1 s", lambda: sett_t(S["t"] - 1), 5)
    knapp("◀|", lambda: sett_t(S["t"] - 1 / S["fps"]))
    spill_knapp = ttk.Button(kontroll, text="▶", width=4, command=lambda: spill_pause())
    spill_knapp.pack(side=tk.LEFT, padx=1)
    knapp("|▶", lambda: sett_t(S["t"] + 1 / S["fps"]))
    knapp("+1 s", lambda: sett_t(S["t"] + 1), 5)
    knapp("+10 s", lambda: sett_t(S["t"] + 10), 6)
    hast_var = tk.StringVar(value="1x")
    ttk.Combobox(kontroll, textvariable=hast_var, width=6, state="readonly",
                 values=["0.25x", "0.5x", "1x", "2x", "4x", "8x", "16x"]).pack(side=tk.LEFT, padx=6)
    glider = ttk.Scale(kontroll, from_=0, to=1, orient=tk.HORIZONTAL,
                       command=lambda v: (None if S["fra_glider"] else sett_t(float(v))))
    glider.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=6)
    tid_tekst = tk.StringVar(value="0:00 / 0:00")
    ttk.Label(kontroll, textvariable=tid_tekst, width=20).pack(side=tk.LEFT)

    def pnavn(i):
        return p_navn[i].get().strip() or f"Punkt {i + 1}"

    def punkter():
        ut = []
        for i in range(ANTALL_PUNKTER):
            if p_lag[i].get().strip():
                try:
                    a = max(1, int(float(p_ant[i].get() or 1)))
                except ValueError:
                    a = 1
                ut.append((i, pnavn(i), p_lag[i].get().strip(), a))
        return ut

    def kolonner():
        return [kol_liste.get(i) for i in kol_liste.curselection()]

    def valgte():
        return [S["liste"][int(i)] for i in tre.selection()]

    def lagre():
        try:
            lagre_liste(S["liste"])
        except Exception as e:
            messagebox.showerror("Lagre", f"Kunne ikke lagre forsok_lag.csv:\n{e}", parent=rot)

    def lagre_oppsett():
        try:
            json.dump(dict(punkter=[dict(navn=pnavn(i), lag=p_lag[i].get(), antall=p_ant[i].get())
                                    for i in range(ANTALL_PUNKTER)], kolonner=kolonner(), xakse=xakse.get()),
                      open(OPPSETTFIL, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
        except Exception:
            pass

    def vis_liste(velg=None):
        tre.delete(*tre.get_children())
        for i, f in enumerate(S["liste"]):
            tre.insert("", tk.END, iid=str(i), values=(
                f.navn, len(f.ankre) or "–",
                "✓" if f.videofil and os.path.exists(rs.rec_sti(f.videofil)) else "✗",
                os.path.basename(f.gcode) if f.gcode else "–"))
        if velg is not None and str(velg) in tre.get_children():
            tre.selection_set(str(velg))
            tre.focus(str(velg))
        mangler = [f.navn for f in S["liste"] if not f.gcode]
        uten = [f.navn for f in S["liste"] if f.gcode and not f.ankre]
        info.set((f"Mangler G-kode: {', '.join(mangler)}\n" if mangler else "")
                 + (f"Mangler anker: {', '.join(uten)}" if uten else "")
                 or "Alle forsøk har G-kode og anker ✓")

    def legg_til():
        stier = filedialog.askopenfilenames(parent=rot, title="Velg datafiler (ett per forsøk)",
                                            filetypes=[("Loggdata", "*.xlsx *.xlsm *.xls *.csv"), ("Alle", "*.*")])
        for s in stier:
            if any(os.path.normcase(f.datafil) == os.path.normcase(s) for f in S["liste"]):
                continue
            stamme = os.path.splitext(os.path.basename(s))[0]
            video = rs.finn_video_for(s)
            if not video:
                kand = os.path.join(os.path.dirname(s), stamme.replace("tc001_", "tc001_video_") + ".avi")
                video = kand if os.path.exists(kand) else ""
            S["liste"].append(ForsokLag(stamme, s, video))
        if stier:
            lagre()
            vis_liste(len(S["liste"]) - 1)
            velg_aktiv()

    def gi_navn():
        f = S["aktiv"]
        if f is None:
            return
        nytt = simpledialog.askstring("Navn", "Nytt navn:", initialvalue=f.navn, parent=rot)
        if nytt:
            f.navn = nytt.strip()
            lagre()
            vis_liste(S["liste"].index(f))

    def fjern():
        for f in valgte():
            if messagebox.askyesno("Fjern", f"Fjerne «{f.navn}» fra listen? (Filene slettes ikke.)", parent=rot):
                S["liste"].remove(f)
                if S["aktiv"] is f:
                    S["aktiv"] = None
        lagre()
        vis_liste()

    # ------------------------------------------------------------
    # Choose files
    # ------------------------------------------------------------
    def velg_gcode():
        forsok = valgte() or ([S["aktiv"]] if S["aktiv"] else [])
        if not forsok:
            messagebox.showinfo("G-kode", "Merk ett eller flere forsøk i lista først.", parent=rot)
            return
        sti = filedialog.askopenfilename(parent=rot, title="Velg slicet fil (G-kode)",
                                         filetypes=[("G-kode", "*.gcode *.gco *.g *.3mf"), ("Alle", "*.*")])
        if not sti:
            return
        rot.configure(cursor="watch")
        rot.update()
        try:
            lt = gcode_lag(sti)
        except Exception as e:
            messagebox.showerror("G-kode", f"Kunne ikke lese G-koden:\n{e}", parent=rot)
            return
        finally:
            rot.configure(cursor="")
        if lt is None or not len(lt):
            messagebox.showerror("G-kode", "Fant ingen lag i fila.", parent=rot)
            return
        for f in forsok:
            f.gcode = sti
        lagre()
        aktiv = S["aktiv"]
        vis_liste(S["liste"].index(aktiv) if aktiv in S["liste"] else None)
        tegn_graf()
        messagebox.showinfo("G-kode", f"{os.path.basename(sti)}: {len(lt)} lag, Z {lt['z'].iloc[0]:.2f}–"
                                      f"{lt['z'].iloc[-1]:.2f} mm, beregnet {lt['t_slutt'].iloc[-1] / 60:.1f} min.\n\n"
                                      "Sett nå et anker i hvert forsøk: spol til starten av lag 1 og trykk "
                                      "«starter her – sett anker».", parent=rot)

    def velg_aktiv(_e=None):
        fokus = tre.focus() or (tre.selection()[0] if tre.selection() else None)
        if fokus is None:
            return
        f = S["liste"][int(fokus)]
        if f is S["aktiv"]:
            return
        stopp()
        rot.configure(cursor="watch")
        rot.update_idletasks()
        try:
            df, t = f.data()
        except Exception as e:
            rot.configure(cursor="")
            messagebox.showerror("Data", f"Kunne ikke lese {f.datafil}:\n{e}", parent=rot)
            return
        if S["video"]:
            S["video"].lukk()
            S["video"] = None
        if f.videofil and os.path.exists(f.videofil):
            try:
                S["video"] = Video(f.videofil)
            except Exception as e:
                messagebox.showwarning("Video", str(e), parent=rot)
        rot.configure(cursor="")
        S["aktiv"] = f
        S["fps"] = f.snitt_fps(S["video"]) if S["video"] else 25.0
        S["maks"] = max(t[-1] if len(t) else 1.0, f.video_tidsrom(S["video"])[1] if S["video"] else 0.0)
        glider.configure(to=S["maks"])
        oppdater_kolonner(df)
        S["t"] = f.ankre[0][1] if f.ankre else min(S["t"], S["maks"])
        vis_synk()
        tegn_graf()

    tre.bind("<<TreeviewSelect>>", velg_aktiv)

    def oppdater_kolonner(df):
        valgt = kolonner() or oppsett.get("kolonner") or STANDARD_KOLONNER
        alle = [c for c in rs.tallkolonner(df) if c not in ("timestamp_ms", "tid_s")]
        if alle == list(kol_liste.get(0, tk.END)):
            return
        kol_liste.delete(0, tk.END)
        for c in alle:
            kol_liste.insert(tk.END, c)
            if c in valgt:
                kol_liste.selection_set(tk.END)
        if not kol_liste.curselection() and alle:
            kol_liste.selection_set(0)

    # ------------------------------------------------------------
    # Synchronisation and anchor layers
    # ------------------------------------------------------------
    def vis_synk():
        f = S["aktiv"]
        if f is None:
            return
        s = f.synk()
        forsk_var.set(f"{f.forskyvning:.2f}" if satt(f.forskyvning) else "")
        lt = f.lagtab()
        gcode_info.set(("" if lt is None else f"G-kode: {os.path.basename(f.gcode)} – {len(lt)} lag, "
                        f"beregnet {lt['t_slutt'].iloc[-1] / 60:.1f} min") +
                       ("" if s is not None else "\n⚠ REC-klokka ikke lest – video ikke synkronisert"))
        tempo.set(("⚠ Ingen G-kode valgt" if lt is None else f.tempo_tekst()))

    def sett_forskyvning(v):
        f = S["aktiv"]
        if f is None or f.synk() is None:
            return
        f.forskyvning = round(v, 3)
        lagre()
        vis_synk()
        oppdater()

    def juster_forskyvning(d):
        f = S["aktiv"]
        if f is not None and satt(f.forskyvning):
            sett_forskyvning(f.forskyvning + d)

    def sett_anker():
        f = S["aktiv"]
        if f is None or f.lagtab() is None:
            messagebox.showinfo("Anker", "Velg et forsøk med G-kode først.", parent=rot)
            return
        nr = tolk_lag(anker_var.get(), f.lagtab())
        if nr is None:
            messagebox.showwarning("Anker", f"Fant ikke lag «{anker_var.get()}».", parent=rot)
            return
        f.ankre = sorted([(n, t) for n, t in f.ankre if n != nr] + [(nr, round(S["t"], 3))])
        tider = [t for _, t in f.ankre]
        if any(b <= a for a, b in zip(tider, tider[1:])):
            messagebox.showwarning("Anker", "Ankrene må komme i samme rekkefølge i tid som lagene. "
                                            "Sjekk lagnummer og plassering.", parent=rot)
        lagre()
        vis_liste(S["liste"].index(f))
        vis_synk()
        tegn_graf()

    def fjern_anker():
        f = S["aktiv"]
        if f is None or not f.ankre:
            return
        tekst = ", ".join(str(n) for n, _ in f.ankre)
        nr = simpledialog.askinteger("Fjern anker", f"Ankre i «{f.navn}»: lag {tekst}\nHvilket lag skal fjernes?",
                                     parent=rot)
        if nr is not None:
            f.ankre = [(n, t) for n, t in f.ankre if n != nr]
            lagre()
            vis_liste(S["liste"].index(f))
            vis_synk()
            tegn_graf()

    def hopp_lag(retning):
        f = S["aktiv"]
        if f is None:
            return
        nr, andel = f.lag_ved_tid(S["t"] + 1e-3)
        if nr is None:
            return
        if retning > 0:
            maal = nr + 1
        else:
            maal = nr if andel > 0.02 else nr - 1
        t = f.tid_for_lag(maal)
        if satt(t):
            sett_t(t)

    def gaa_til_lag():
        f = S["aktiv"]
        if f is None:
            return
        nr = tolk_lag(gaa_var.get(), f.lagtab())
        if nr is not None and satt(f.tid_for_lag(nr)):
            sett_t(f.tid_for_lag(nr))

    def gaa_til_punkt(i):
        f = S["aktiv"]
        if f is None or not p_lag[i].get().strip():
            return
        nr = tolk_lag(p_lag[i].get(), f.lagtab())
        if nr is not None and satt(f.tid_for_lag(nr)):
            sett_t(f.tid_for_lag(nr))

    # ------------------------------------------------------------
    # Plot and video
    # ------------------------------------------------------------
    def tegn_graf():
        f = S["aktiv"]
        fig.clear()
        S["ax"] = None
        if f is None:
            lerret.draw()
            return
        df, t = f.data()
        ax = fig.add_subplot(111)
        for i, k in enumerate(kolonner()[:3]):
            ax.plot(t / 60, pd.to_numeric(df[k], errors="coerce"), lw=0.7, color=FARGER[i], label=k)
        for nr, tid in f.ankre:
            ax.axvline(tid / 60, color="k", ls=":", lw=1)
            ax.text(tid / 60, 0.02, f"⚓{nr}", transform=ax.get_xaxis_transform(), fontsize=8, ha="left")
        lt = f.lagtab()
        if lt is not None and f.ankre:
            for i, pn, lagtekst, ant in punkter():
                n0 = tolk_lag(lagtekst, lt)
                if n0 is None:
                    continue
                n1 = min(n0 + ant, len(lt))
                a, b = f.tid_for_lag(n0), f.tid_for_lag(n1) if n0 + ant <= len(lt) else f.tid_for_lag(len(lt), 1.0)
                if satt(a) and satt(b):
                    ax.axvspan(a / 60, b / 60, color=PUNKTFARGER[i], alpha=0.25)
                    ax.text(a / 60, 1.0, f" P{i + 1}", color=PUNKTFARGER[i], transform=ax.get_xaxis_transform(),
                            va="top", fontsize=9, fontweight="bold")
        ax.set_xlim(0, S["maks"] / 60)
        sett_tidsakse(ax, "tid_s [m:ss]   (⚓ = anker, farget = lagene i P1–P3)")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8, loc="upper right")
        ax.set_title(f"{f.navn}  –  klikk i grafen for å hoppe dit", fontsize=9)
        S["markor"] = ax.axvline(S["t"] / 60, color="k", lw=1.2, animated=True)
        S["ax"] = ax
        S["bg"] = None
        lerret.draw()
        oppdater()

    def ved_tegning(_e):
        if S["ax"] is not None:
            S["bg"] = lerret.copy_from_bbox(S["ax"].bbox)
            tegn_markor()

    def tegn_markor():
        if S["bg"] is None or S["ax"] is None:
            return
        lerret.restore_region(S["bg"])
        S["ax"].draw_artist(S["markor"])
        lerret.blit(S["ax"].bbox)

    lerret.mpl_connect("draw_event", ved_tegning)
    lerret.mpl_connect("button_press_event",
                       lambda e: sett_t(e.xdata * 60) if e.inaxes is S["ax"] and e.xdata is not None else None)

    def vis_bilde(bgr):
        bw, bh = max(video_lb.winfo_width(), 40), max(video_lb.winfo_height(), 40)
        if bgr is None:
            video_lb.configure(image="", text="(ingen video / utenfor video)")
            S["foto"] = None
            return
        h, w = bgr.shape[:2]
        s = min(bw / w, bh / h)
        if abs(s - 1) > 0.01:
            bgr = cv2.resize(bgr, (max(1, int(w * s)), max(1, int(h * s))), interpolation=cv2.INTER_AREA)
        S["foto"] = ImageTk.PhotoImage(Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)))
        video_lb.configure(image=S["foto"], text="")

    def lagtekst(f, t):
        lt = f.lagtab()
        if lt is None:
            return "lag: velg G-kode"
        if not f.ankre:
            return "lag: sett et anker (start av lag 1)"
        nr, andel = f.lag_ved_tid(t)
        if nr is None:
            return "før lag 1"
        r = lt.iloc[nr - 1]
        inn = t - f.tid_for_lag(nr)
        return f"Lag {nr} / {len(lt)}   Z = {r['z']:.2f} mm   (+{inn:.1f} s inn i laget, {100 * andel:.0f} %)"

    def oppdater():
        f = S["aktiv"]
        if f is None:
            return
        S["t"] = min(max(S["t"], 0.0), S["maks"])
        v = S["video"]
        vis_bilde(v.bilde(f.bilde_for_tid(S["t"], v)) if v else None)
        if S["markor"] is not None:
            S["markor"].set_xdata([S["t"] / 60] * 2)
            tegn_markor()
        rec = f"   REC {rs.fmt_rec(f.rec_for_tid(S['t']))}" if (v is not None and f.kart() is not None) else ""
        posisjon.set(f"tid_s = {S['t']:.2f}{rec}     {lagtekst(f, S['t'])}")
        S["fra_glider"] = True
        glider.set(S["t"])
        S["fra_glider"] = False
        tid_tekst.set(f"{fmt_tid(S['t'] / 60, 1)} / {fmt_tid(S['maks'] / 60, 1)}")

    def sett_t(t):
        S["t"] = t
        oppdater()

    def spill_pause():
        if S["spiller"]:
            stopp()
        elif S["aktiv"] is not None:
            S["spiller"] = True
            S["sist"] = time.perf_counter()
            spill_knapp.configure(text="⏸")
            tikk()

    def stopp():
        S["spiller"] = False
        spill_knapp.configure(text="▶")
        if S["jobb"]:
            rot.after_cancel(S["jobb"])
            S["jobb"] = None

    def tikk():
        if not S["spiller"]:
            return
        na = time.perf_counter()
        try:
            hast = float(hast_var.get().rstrip("x"))
        except ValueError:
            hast = 1.0
        S["t"] += (na - S["sist"]) * hast
        S["sist"] = na
        if S["t"] >= S["maks"]:
            S["t"] = S["maks"]
            oppdater()
            stopp()
            return
        oppdater()
        S["jobb"] = rot.after(max(1, int(1000 / min(S["fps"], 30) - (time.perf_counter() - na) * 1000)), tikk)

    def tast(fn):
        if not isinstance(rot.focus_get(), (ttk.Entry, tk.Entry, ttk.Combobox, ttk.Spinbox, tk.Listbox, ttk.Treeview)):
            fn()

    rot.bind("<space>", lambda e: tast(spill_pause))
    rot.bind("<Left>", lambda e: tast(lambda: sett_t(S["t"] - 1 / S["fps"])))
    rot.bind("<Right>", lambda e: tast(lambda: sett_t(S["t"] + 1 / S["fps"])))
    rot.bind("<Shift-Left>", lambda e: tast(lambda: sett_t(S["t"] - 1)))
    rot.bind("<Shift-Right>", lambda e: tast(lambda: sett_t(S["t"] + 1)))
    rot.bind("<Prior>", lambda e: tast(lambda: hopp_lag(-1)))
    rot.bind("<Next>", lambda e: tast(lambda: hopp_lag(+1)))

    # ------------------------------------------------------------
    # Read the recording clock
    # ------------------------------------------------------------
    def les_rec():
        forsok = [f for f in (valgte() if len(tre.selection()) > 1 else S["liste"])
                  if f.videofil and os.path.exists(f.videofil)]
        ny = [f for f in forsok if not os.path.exists(rs.rec_sti(f.videofil))]
        if not ny:
            if not forsok or not messagebox.askyesno("REC-klokke", "Allerede lest. Lese på nytt for valgte?", parent=rot):
                return
            ny = forsok
        stopp()
        ko, avbryt = queue.Queue(), threading.Event()

        def jobb():
            res = []
            for j, f in enumerate(ny):
                try:
                    df, t = f.data()
                    r = rs.lag_rec_synk(f.videofil, df, t, avbryt=avbryt, fremdrift=lambda a, tx, j=j, f=f: ko.put(
                        ("fremdrift", (j + a) / len(ny), f"{f.navn}: {tx}")))
                    if r is None:
                        break
                    res.append((f, r))
                except Exception as e:
                    res.append((f, str(e)))
            ko.put(("ferdig", res))

        dlg = tk.Toplevel(rot)
        dlg.title("Leser REC-klokka …")
        dlg.transient(rot)
        pb = ttk.Progressbar(dlg, length=480, mode="determinate", maximum=1.0)
        pb.pack(padx=12, pady=(12, 4))
        txt = tk.StringVar(value="Starter …")
        ttk.Label(dlg, textvariable=txt).pack(padx=12)
        ttk.Button(dlg, text="Avbryt", command=avbryt.set).pack(pady=8)
        threading.Thread(target=jobb, daemon=True).start()

        def les():
            try:
                while True:
                    m = ko.get_nowait()
                    if m[0] == "fremdrift":
                        pb.configure(value=m[1])
                        txt.set(m[2])
                        continue
                    dlg.destroy()
                    linjer = []
                    for f, r in m[1]:
                        f.glem_synk()
                        if isinstance(r, str):
                            linjer.append(f"{f.navn}: FEIL – {r}")
                        else:
                            f.forskyvning = r["forslag"]
                            linjer.append(f"{f.navn}: REC − tid_s = {r['forslag']:.2f} s")
                    lagre()
                    a = S["aktiv"]
                    S["aktiv"] = None
                    vis_liste(S["liste"].index(a) if a in S["liste"] else None)
                    if a is not None:
                        velg_aktiv()
                    messagebox.showinfo("REC-klokke", "\n".join(linjer) or "Avbrutt.", parent=rot)
                    return
            except queue.Empty:
                pass
            rot.after(150, les)

        rot.after(150, les)

    # ------------------------------------------------------------
    # Comparison and export
    # ------------------------------------------------------------
    def forbered():
        p = punkter()
        if not p:
            messagebox.showinfo("Punkter", "Skriv lag eller Z for minst ett punkt (f.eks. 145 eller 29 mm).", parent=rot)
            return None
        k = kolonner()
        if not k:
            messagebox.showinfo("Kolonner", "Merk minst én kolonne.", parent=rot)
            return None
        forsok = valgte() if len(tre.selection()) > 1 else S["liste"]
        rot.configure(cursor="watch")
        rot.update_idletasks()
        try:
            data, stat, rep, hoppet = trekk_ut(forsok, p, k)
        finally:
            rot.configure(cursor="")
        if hoppet:
            messagebox.showwarning("Uttrekk", "Hoppet over:\n" + "\n".join(hoppet), parent=rot)
        lagre_oppsett()
        return forsok, p, k, data, stat, rep

    def plot_sammenligning():
        r = forbered()
        if not r:
            return
        forsok, p, k, data, stat, rep = r
        vindu = tk.Toplevel(rot)
        vindu.title("Sammenligning – samme lag i alle forsøk")
        vindu.geometry("1300x820")
        tab = ttk.Treeview(vindu, columns=("punkt", "lag", "z", "kol", "n", "snitt", "sd", "spenn", "varighet"),
                           show="headings", height=min(9, max(3, len(rep))))
        for c, tekst, b in (("punkt", "Punkt", 130), ("lag", "Lag", 70), ("z", "Z [mm]", 70), ("kol", "Kolonne", 120),
                            ("n", "Forsøk", 60), ("snitt", "Snitt av snitt", 110), ("sd", "SD mellom forsøk", 120),
                            ("spenn", "Spenn", 80), ("varighet", "Lagtid snitt [s]", 110)):
            tab.heading(c, text=tekst)
            tab.column(c, width=b, anchor="center")
        for _, x in rep.iterrows():
            tab.insert("", tk.END, values=(x["punkt"], x["lag"], f"{x['z_mm']:.2f}", x["kolonne"], x["antall_forsok"],
                                           f"{x['snitt_av_snitt']:.2f}", f"{x['sd_mellom_forsok']:.2f}",
                                           f"{x['spenn']:.2f}", f"{x['snitt_varighet_s']:.1f}"))
        tab.pack(side=tk.BOTTOM, fill=tk.X)
        f2 = Figure(figsize=(11, 6), dpi=100, layout="constrained")
        tegn_sammenligning(f2, data, p, k, [f.navn for f in forsok], xakse.get())
        c2 = FigureCanvasTkAgg(f2, master=vindu)
        NavigationToolbar2Tk(c2, vindu).update()
        c2.get_tk_widget().pack(fill=tk.BOTH, expand=True)
        c2.draw()

    def eksporter():
        r = forbered()
        if not r:
            return
        forsok, p, k, data, stat, rep = r
        sti = filedialog.asksaveasfilename(parent=rot, defaultextension=".xlsx", initialdir=HER,
                                           initialfile=f"lag_uttrekk_{dt.datetime.now():%Y%m%d_%H%M}.xlsx",
                                           filetypes=[("Excel", "*.xlsx")])
        if not sti:
            return
        try:
            eksporter_excel(sti, forsok, p, k, data, stat, rep)
        except Exception as e:
            messagebox.showerror("Eksport", f"Kunne ikke lagre:\n{e}", parent=rot)
            return
        messagebox.showinfo("Eksport", f"Lagret:\n{sti}", parent=rot)

    def side_om_side():
        forsok = [f for f in (valgte() if len(tre.selection()) > 1 else S["liste"])
                  if f.videofil and os.path.exists(f.videofil) and f.lagtab() is not None and f.ankre][:4]
        if len(forsok) < 2:
            messagebox.showinfo("Videoer", "Trenger minst to forsøk med video, G-kode og anker.", parent=rot)
            return
        stopp()
        videoer = [Video(f.videofil) for f in forsok]
        V = dict(nr=int(synk_var.get()[1:]) - 1, rel=0.0, spiller=False, sist=None, jobb=None,
                 foto=[None] * len(forsok), fra=False,
                 fps=min(f.snitt_fps(v) for f, v in zip(forsok, videoer)))
        vindu = tk.Toplevel(rot)
        vindu.geometry("1500x860")
        topp = ttk.Frame(vindu, padding=6)
        topp.pack(side=tk.TOP, fill=tk.X)
        ttk.Label(topp, text="Synk på starten av laget i:", font=("TkDefaultFont", 10, "bold")).pack(side=tk.LEFT)
        pk = []
        for i in range(ANTALL_PUNKTER):
            b = tk.Button(topp, text=f"P{i + 1}  {pnavn(i)} ({p_lag[i].get() or '–'})", fg="white", bg=PUNKTFARGER[i],
                          relief=tk.FLAT, padx=10, command=lambda i=i: bytt(i))
            b.pack(side=tk.LEFT, padx=4)
            pk.append(b)
        ttk.Label(topp, text="   ◀/▶ lag:").pack(side=tk.LEFT)
        ttk.Button(topp, text="◀", width=3, command=lambda: lag_skift(-1)).pack(side=tk.LEFT)
        ttk.Button(topp, text="▶", width=3, command=lambda: lag_skift(1)).pack(side=tk.LEFT)
        lag_lbl = tk.StringVar()
        ttk.Label(topp, textvariable=lag_lbl, font=("TkDefaultFont", 10, "bold")).pack(side=tk.LEFT, padx=10)
        kontr = ttk.Frame(vindu, padding=6)
        kontr.pack(side=tk.BOTTOM, fill=tk.X)
        nett = ttk.Frame(vindu)
        nett.pack(side=tk.TOP, fill=tk.BOTH, expand=True)
        bilder, st = [], []
        for i, f in enumerate(forsok):
            r = ttk.Frame(nett, padding=3)
            r.grid(row=0, column=i, sticky="nsew")
            nett.columnconfigure(i, weight=1, uniform="v")
            ttk.Label(r, text=f.navn, font=("TkDefaultFont", 11, "bold"), foreground=FARGER[i]).pack(anchor="w")
            lb = tk.Label(r, bg="black", fg="gray")
            lb.pack(fill=tk.BOTH, expand=True)
            s = tk.StringVar()
            ttk.Label(r, textvariable=s).pack(anchor="w")
            bilder.append(lb)
            st.append(s)
        nett.rowconfigure(0, weight=1)
        for tekst, cmd in (("⏮ lagstart", lambda: sett(0.0)), ("−1 s", lambda: sett(V["rel"] - 1)),
                           ("◀|", lambda: sett(V["rel"] - 1 / V["fps"]))):
            ttk.Button(kontr, text=tekst, command=cmd).pack(side=tk.LEFT, padx=1)
        sp = ttk.Button(kontr, text="▶", width=4, command=lambda: spill2())
        sp.pack(side=tk.LEFT, padx=1)
        for tekst, cmd in (("|▶", lambda: sett(V["rel"] + 1 / V["fps"])), ("+1 s", lambda: sett(V["rel"] + 1))):
            ttk.Button(kontr, text=tekst, command=cmd).pack(side=tk.LEFT, padx=1)
        h2 = tk.StringVar(value="1x")
        ttk.Combobox(kontr, textvariable=h2, width=6, state="readonly",
                     values=["0.25x", "0.5x", "1x", "2x", "4x"]).pack(side=tk.LEFT, padx=6)
        gl2 = ttk.Scale(kontr, from_=-5, to=60, orient=tk.HORIZONTAL,
                        command=lambda v: None if V["fra"] else sett(float(v)))
        gl2.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=6)
        tid2 = tk.StringVar()
        ttk.Label(kontr, textvariable=tid2, width=22, font=("TkDefaultFont", 10, "bold")).pack(side=tk.LEFT)

        def lagnr(f):
            return tolk_lag(V.get("lagtekst", ""), f.lagtab())

        def bytt(i):
            if not p_lag[i].get().strip():
                messagebox.showinfo("Punkt", f"P{i + 1} har ikke lag/Z.", parent=vindu)
                return
            V["nr"], V["lagtekst"], V["rel"] = i, p_lag[i].get().strip(), 0.0
            for j, b in enumerate(pk):
                b.configure(relief=tk.SUNKEN if j == i else tk.FLAT)
            vindu.title(f"Side om side – t = 0 ved starten av lag {p_lag[i].get()} (P{i + 1})")
            oppdater2()

        def lag_skift(d):
            f0 = forsok[0]
            n = lagnr(f0)
            if n is not None:
                V["lagtekst"], V["rel"] = str(max(1, n + d)), 0.0
                oppdater2()

        def null(i):
            n = lagnr(forsok[i])
            return forsok[i].tid_for_lag(n) if n is not None else NAN

        def vis(i, bgr):
            lb = bilder[i]
            bw, bh = max(lb.winfo_width(), 40), max(lb.winfo_height(), 40)
            if bgr is None:
                lb.configure(image="", text="utenfor video")
                return
            h, w = bgr.shape[:2]
            s = min(bw / w, bh / h)
            bgr = cv2.resize(bgr, (max(1, int(w * s)), max(1, int(h * s))), interpolation=cv2.INTER_AREA)
            V["foto"][i] = ImageTk.PhotoImage(Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)))
            lb.configure(image=V["foto"][i], text="")

        def oppdater2():
            n = lagnr(forsok[0])
            varighet = []
            for i, (f, v) in enumerate(zip(forsok, videoer)):
                t0 = null(i)
                if not satt(t0):
                    st[i].set("lag ikke funnet")
                    continue
                if n is not None and n < len(f.lagtab()):
                    varighet.append(f.tid_for_lag(n + 1) - t0)
                tid = t0 + V["rel"]
                vis(i, v.bilde(f.bilde_for_tid(tid, v)))
                st[i].set(f"tid_s {tid:.2f}   REC {rs.fmt_rec(f.rec_for_tid(tid))}   {lagtekst(f, tid)}")
            lt = forsok[0].lagtab()
            if n is not None:
                lag_lbl.set(f"Lag {n}  (Z = {lt['z'].iloc[n - 1]:.2f} mm)" +
                            (f"   lagtid: {' / '.join(f'{x:.1f}' for x in varighet)} s" if varighet else ""))
                gl2.configure(to=max(10.0, max(varighet) * 1.5 if varighet else 60))
            V["fra"] = True
            gl2.set(V["rel"])
            V["fra"] = False
            tid2.set(f"lagstart {'+' if V['rel'] >= 0 else '−'} {abs(V['rel']):.2f} s")

        def sett(r):
            V["rel"] = r
            oppdater2()

        def spill2():
            if V["spiller"]:
                stopp2()
            else:
                V["spiller"], V["sist"] = True, time.perf_counter()
                sp.configure(text="⏸")
                tikk2()

        def stopp2():
            V["spiller"] = False
            sp.configure(text="▶")
            if V["jobb"]:
                vindu.after_cancel(V["jobb"])
                V["jobb"] = None

        def tikk2():
            if not V["spiller"]:
                return
            na = time.perf_counter()
            try:
                hast = float(h2.get().rstrip("x"))
            except ValueError:
                hast = 1.0
            V["rel"] += (na - V["sist"]) * hast
            V["sist"] = na
            oppdater2()
            V["jobb"] = vindu.after(max(1, int(1000 / min(V["fps"], 30) - (time.perf_counter() - na) * 1000)), tikk2)

        vindu.bind("<space>", lambda e: spill2())
        vindu.bind("<Left>", lambda e: sett(V["rel"] - 1 / V["fps"]))
        vindu.bind("<Right>", lambda e: sett(V["rel"] + 1 / V["fps"]))
        vindu.bind("<Prior>", lambda e: lag_skift(-1))
        vindu.bind("<Next>", lambda e: lag_skift(1))

        def lukk2():
            stopp2()
            for v in videoer:
                v.lukk()
            vindu.destroy()

        vindu.protocol("WM_DELETE_WINDOW", lukk2)
        start_nr = V["nr"] if p_lag[V["nr"]].get().strip() else next(
            (i for i in range(ANTALL_PUNKTER) if p_lag[i].get().strip()), None)
        if start_nr is None:
            V["lagtekst"] = "1"
            vindu.after(200, oppdater2)
        else:
            vindu.after(200, lambda: bytt(start_nr))

    def lukk():
        stopp()
        lagre_oppsett()
        if S["video"]:
            S["video"].lukk()
        rot.destroy()

    rot.protocol("WM_DELETE_WINDOW", lukk)
    if not os.path.exists(LISTEFIL) and S["liste"]:
        lagre()
    vis_liste(0 if S["liste"] else None)
    if S["liste"]:
        rot.after(200, velg_aktiv)
    rot.mainloop()


if __name__ == "__main__":
    start()
