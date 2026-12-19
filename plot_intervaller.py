# ------------------------------------------------------------
# Time axis helpers and a simple tool for plotting log data in intervals
# Used by rec_synk.py and gcode_lag.py.
# ------------------------------------------------------------


import os
import re
import sys
import datetime as dt

import numpy as np
import pandas as pd
import matplotlib
import matplotlib.ticker as mticker
from matplotlib.figure import Figure

STANDARD_FIL = "Data_VEGAUTENVIFTE.xlsx"
TIDSENHETER = ["auto", "sekunder", "minutter", "timer", "millisekunder", "klokkeslett/dato"]


# ------------------------------------------------------------
# Reading data
# ------------------------------------------------------------
def les_excel(sti, ark=0):
    df = pd.read_excel(sti, sheet_name=ark)
    df = df.dropna(axis=1, how="all").dropna(axis=0, how="all")
    df.columns = [str(c).strip() for c in df.columns]
    return df


def ark_navn(sti):
    return pd.ExcelFile(sti).sheet_names


def gjett_tidskolonne(df):
    nokkel = re.compile(r"^(t|tid|time|timestamp|tidspunkt|elapsed|t_s|t_min|sek|sekunder|seconds?)\b|tid|time",
                        re.IGNORECASE)
    for c in df.columns:
        if nokkel.search(c):
            return c
    for c in df.columns:
        if pd.api.types.is_datetime64_any_dtype(df[c]) or pd.api.types.is_numeric_dtype(df[c]):
            return c
    return df.columns[0]


def gjett_enhet(navn):
    n = navn.lower()
    if re.search(r"\bms\b|millisek|_ms\b|\[ms\]", n):
        return "millisekunder"
    if re.search(r"min", n):
        return "minutter"
    if re.search(r"\bh\b|timer|hour|\[h\]|_h\b", n):
        return "timer"
    return "sekunder"


# ------------------------------------------------------------
# Time conversion
# ------------------------------------------------------------
# Time column -> minutes
def tid_i_minutter(serie, enhet="auto"):
    s = serie
    if enhet == "auto":
        if pd.api.types.is_datetime64_any_dtype(s) or pd.api.types.is_timedelta64_dtype(s) \
                or s.dropna().map(lambda v: isinstance(v, (dt.time, dt.datetime, dt.timedelta))).all():
            enhet = "klokkeslett/dato"
        else:
            enhet = gjett_enhet(str(s.name))

    if enhet == "klokkeslett/dato":
        ikke_tom = s.dropna()
        if pd.api.types.is_timedelta64_dtype(s) or ikke_tom.map(lambda v: isinstance(v, dt.timedelta)).all():
            td = pd.to_timedelta(s, errors="coerce")
        else:
            if ikke_tom.map(lambda v: isinstance(v, dt.time)).all():
                s = s.map(lambda v: dt.datetime.combine(dt.date(2000, 1, 1), v) if isinstance(v, dt.time) else pd.NaT)
            s = pd.to_datetime(s, errors="coerce")
            td = s - s.dropna().iloc[0].normalize()
            forste = td.dropna().iloc[0]
            td = td.where(td >= forste - pd.Timedelta(hours=1), td + pd.Timedelta(days=1))
        return td.dt.total_seconds() / 60.0, enhet

    tall = pd.to_numeric(s, errors="coerce")
    faktor = {"sekunder": 1 / 60, "minutter": 1, "timer": 60, "millisekunder": 1 / 60000}[enhet]
    return tall * faktor, enhet


def tidsinfo(tid_min, enhet):
    t = pd.Series(tid_min).dropna()
    return dict(klokke=(enhet == "klokkeslett/dato"),
                t0=float(t.min()) if len(t) else 0.0, t1=float(t.max()) if len(t) else 0.0)


# Minutes -> m:ss.cc
def fmt_tid(m, des=2):
    if m is None or (isinstance(m, float) and np.isnan(m)):
        return "–"
    fortegn = "-" if m < 0 else ""
    tot = round(abs(m) * 60, des)
    h, rest = divmod(tot, 3600)
    mi, s = divmod(rest, 60)
    sek = f"{s:0{3 + des}.{des}f}" if des else f"{int(round(s)):02d}"
    if des:
        sek = sek.rstrip("0").rstrip(".")
        if len(sek.split(".")[0]) < 2:
            sek = "0" + sek
    return f"{fortegn}{int(h)}:{int(mi):02d}:{sek}" if h else f"{fortegn}{int(mi)}:{sek}"


def _tall(x):
    return float(x.replace(",", "."))


# Text -> minutes on the time axis of the data
def tolk_tid(tekst, info=None, margin=1.0):
    t = tekst.strip().replace(" ", "")
    if not t:
        raise ValueError("Tom tid")
    info = info or {}
    if ":" not in t and t.count(".") == 2:
        a, b, c = t.split(".")
        if not all(x.isdigit() for x in (a, b, c)):
            raise ValueError(f"Forstår ikke tiden «{tekst}»")
        kandidater = [int(a) + (int(b) + int(c) / 10 ** len(c)) / 60,
                      int(a) * 60 + int(b) + int(c) / 60]
        return _velg(kandidater, info, margin)
    if ":" not in t:
        if not re.fullmatch(r"\d+(?:[.,]\d+)?", t):
            raise ValueError(f"Forstår ikke tiden «{tekst}»")
        v = _tall(t)
        return info.get("t0", 0.0) + v if info.get("klokke") else v
    deler = t.split(":")
    if len(deler) > 3 or not all(re.fullmatch(r"\d+(?:[.,]\d+)?", d) for d in deler) \
            or any(re.search(r"[.,]", d) for d in deler[:-1]):
        raise ValueError(f"Forstår ikke tiden «{tekst}». Skriv f.eks. 15:28.24 eller 1:02:03")
    v = [_tall(d) for d in deler]
    if len(v) == 3:
        kandidater = [v[0] * 60 + v[1] + v[2] / 60]
    else:
        kandidater = [v[0] + v[1] / 60]
        if info.get("klokke"):
            hel, _, sek = deler[1].replace(",", ".").partition(".")
            kandidater.append(v[0] * 60 + float(hel) + (float(sek) / 60 if sek else 0.0))
    return _velg(kandidater, info, margin)


def _velg(kandidater, info, margin):
    if info and len(kandidater) > 1:
        for k in kandidater:
            if info["t0"] - margin <= k <= info["t1"] + margin:
                return k
    return kandidater[0]


# '15:28-16:02; 20-25' -> list of intervals in minutes
def tolk_intervaller(tekst, info=None):
    ut = []
    for bit in re.split(r"[;\n]+|\s*,\s+(?=\d)", tekst.strip()):
        bit = bit.strip()
        if not bit:
            continue
        m = re.fullmatch(r"([\d:.,\s]+?)\s*(?:-|–|—|til)\s*([\d:.,\s]+)", bit)
        if not m:
            raise ValueError(f"Forstår ikke intervallet «{bit}». Skriv f.eks. 15:28.24-16:02 eller 2-5")
        a, b = (tolk_tid(x, info) for x in m.groups())
        if b <= a:
            raise ValueError(f"Slutt må være etter start i «{bit}»")
        ut.append((a, b))
    return ut


# ------------------------------------------------------------
# Plotting
# ------------------------------------------------------------
# Ticks on whole seconds or minutes
class TidLocator(mticker.Locator):
    STEG = [0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1, 2, 5, 10, 15, 30, 60, 120, 300, 600, 900, 1800, 3600, 7200]

    def __init__(self, n=7):
        self.n = n
        self.steg = 60

    def __call__(self):
        a, b = self.axis.get_view_interval()
        return self.tick_values(a, b)

    def tick_values(self, a, b):
        a, b = min(a, b), max(a, b)
        spenn = max((b - a) * 60, 1e-9)
        self.steg = next((s for s in self.STEG if spenn / s <= self.n), self.STEG[-1])
        start = np.ceil(a * 60 / self.steg - 1e-9) * self.steg
        return np.arange(start, b * 60 + 1e-9, self.steg) / 60


def sett_tidsakse(ax, tekst="Tid [m:ss]"):
    loc = TidLocator()
    ax.xaxis.set_major_locator(loc)
    ax.xaxis.set_major_formatter(mticker.FuncFormatter(
        lambda x, _: fmt_tid(x, 0 if loc.steg >= 1 else (1 if loc.steg >= 0.1 else 2))))
    ax.set_xlabel(tekst)


def fmt_intervall(a, b):
    return f"{fmt_tid(a)}–{fmt_tid(b)}"


# Plots the chosen columns and returns statistics
def tegn(fig, df, tid_min, kolonner, intervaller, modus="side", delt_y=True, vis_snitt=True):
    fig.clear()
    if not kolonner or not intervaller:
        ax = fig.add_subplot(111)
        ax.text(0.5, 0.5, "Velg minst én datakolonne og ett intervall", ha="center", va="center")
        ax.set_axis_off()
        return []

    farger = matplotlib.rcParams["axes.prop_cycle"].by_key()["color"]
    stat = []

    if modus == "side":
        n = len(intervaller)
        akser = fig.subplots(1, n, sharey=delt_y, squeeze=False)[0]
        for i, ((a, b), ax) in enumerate(zip(intervaller, akser)):
            maske = (tid_min >= a) & (tid_min <= b)
            for j, k in enumerate(kolonner):
                y = pd.to_numeric(df.loc[maske, k], errors="coerce")
                ax.plot(tid_min[maske], y, color=farger[j % len(farger)], lw=1.2, label=k)
                if vis_snitt and y.notna().any():
                    ax.axhline(y.mean(), color=farger[j % len(farger)], lw=0.8, ls="--", alpha=0.6)
                stat.append(_stat(a, b, k, y))
            ax.set_title(fmt_intervall(a, b), fontsize=10)
            ax.set_xlim(a, b)
            sett_tidsakse(ax)
            ax.grid(alpha=0.3)
            if maske.sum() == 0:
                ax.text(0.5, 0.5, "Ingen data\ni intervallet", transform=ax.transAxes,
                        ha="center", va="center", color="gray")
            if i == 0:
                ax.set_ylabel(", ".join(kolonner) if len(kolonner) <= 2 else "Verdi")
        akser[0].legend(fontsize=8, loc="best")
    else:
        ax = fig.add_subplot(111)
        stiler = ["-", "--", ":", "-."]
        for i, (a, b) in enumerate(intervaller):
            maske = (tid_min >= a) & (tid_min <= b)
            for j, k in enumerate(kolonner):
                y = pd.to_numeric(df.loc[maske, k], errors="coerce")
                if len(kolonner) == 1:
                    farge, stil = farger[i % len(farger)], "-"
                else:
                    farge, stil = farger[i % len(farger)], stiler[j % len(stiler)]
                navn = fmt_intervall(a, b) + (f" · {k}" if len(kolonner) > 1 else "")
                ax.plot(tid_min[maske] - a, y, color=farge, ls=stil, lw=1.2, label=navn)
                stat.append(_stat(a, b, k, y))
        sett_tidsakse(ax, "Tid fra intervallstart [m:ss]")
        ax.set_ylabel(", ".join(kolonner) if len(kolonner) <= 2 else "Verdi")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8, loc="best")

    fig.tight_layout()
    return stat


def _stat(a, b, k, y):
    y = y.dropna()
    return dict(intervall=fmt_intervall(a, b), kolonne=k, n=len(y),
                snitt=y.mean() if len(y) else np.nan, sd=y.std() if len(y) > 1 else np.nan,
                min=y.min() if len(y) else np.nan, maks=y.max() if len(y) else np.nan)


def _fmt(x):
    return f"{x:g}".replace(".", ",")


# ------------------------------------------------------------
# User interface
# ------------------------------------------------------------
def start_gui(startfil=None):
    import tkinter as tk
    from tkinter import ttk, filedialog, messagebox
    from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk

    rot = tk.Tk()
    rot.title("Plot tidsintervall fra Excel")
    rot.geometry("1300x760")
    rot.minsize(900, 600)

    tilstand = {"sti": None, "df": None}

    panel = ttk.Frame(rot, padding=8)
    panel.pack(side=tk.LEFT, fill=tk.Y)

    filtekst = tk.StringVar(value="Ingen fil valgt")
    topp = ttk.Frame(panel)
    topp.pack(fill=tk.X)
    ttk.Button(topp, text="Åpne Excel-fil …", command=lambda: velg_fil()).pack(side=tk.LEFT, expand=True, fill=tk.X)
    ttk.Button(topp, text="▶ Plot", command=lambda: plot()).pack(side=tk.LEFT, expand=True, fill=tk.X, padx=(4, 0))
    ttk.Label(panel, textvariable=filtekst, wraplength=260, foreground="gray").pack(fill=tk.X, pady=(2, 8))

    ttk.Label(panel, text="Ark").pack(anchor="w")
    ark_var = tk.StringVar()
    ark_boks = ttk.Combobox(panel, textvariable=ark_var, state="readonly")
    ark_boks.pack(fill=tk.X)
    ark_boks.bind("<<ComboboxSelected>>", lambda e: last_ark())

    ttk.Label(panel, text="Tidskolonne").pack(anchor="w", pady=(8, 0))
    tid_var = tk.StringVar()
    tid_boks = ttk.Combobox(panel, textvariable=tid_var, state="readonly")
    tid_boks.pack(fill=tk.X)
    tid_boks.bind("<<ComboboxSelected>>", lambda e: oppdater_tidsinfo())

    ttk.Label(panel, text="Tidsenhet i fila").pack(anchor="w", pady=(8, 0))
    enhet_var = tk.StringVar(value="auto")
    enhet_boks = ttk.Combobox(panel, textvariable=enhet_var, values=TIDSENHETER, state="readonly")
    enhet_boks.pack(fill=tk.X)
    enhet_boks.bind("<<ComboboxSelected>>", lambda e: oppdater_tidsinfo())
    tidsinfo = tk.StringVar()
    ttk.Label(panel, textvariable=tidsinfo, foreground="gray", wraplength=260).pack(fill=tk.X)

    ttk.Label(panel, text="Datakolonner (Ctrl-klikk for flere)").pack(anchor="w", pady=(8, 0))
    kol_liste = tk.Listbox(panel, selectmode=tk.EXTENDED, height=5, exportselection=False)
    kol_liste.pack(fill=tk.X)

    ttk.Separator(panel).pack(fill=tk.X, pady=5)
    ttk.Label(panel, text="Intervall (m:ss.cc, f.eks. 15:28.24)").pack(anchor="w")
    rad = ttk.Frame(panel)
    rad.pack(fill=tk.X)
    start_var, slutt_var = tk.StringVar(), tk.StringVar()
    ttk.Label(rad, text="fra").pack(side=tk.LEFT)
    ttk.Entry(rad, textvariable=start_var, width=9).pack(side=tk.LEFT, padx=2)
    ttk.Label(rad, text="til").pack(side=tk.LEFT)
    ttk.Entry(rad, textvariable=slutt_var, width=9).pack(side=tk.LEFT, padx=2)
    ttk.Button(rad, text="Legg til", command=lambda: legg_til()).pack(side=tk.LEFT, padx=4)

    ttk.Label(panel, text="… eller flere (15:28.24-16:02; 20:00-25:30)").pack(anchor="w", pady=(6, 0))
    flere_var = tk.StringVar()
    flere = ttk.Entry(panel, textvariable=flere_var)
    flere.pack(fill=tk.X)
    flere.bind("<Return>", lambda e: legg_til_flere())
    ttk.Button(panel, text="Legg til alle", command=lambda: legg_til_flere()).pack(fill=tk.X, pady=2)

    int_liste = tk.Listbox(panel, height=4, exportselection=False)
    int_liste.pack(fill=tk.X, pady=(4, 0))
    knapper = ttk.Frame(panel)
    knapper.pack(fill=tk.X)
    ttk.Button(knapper, text="Fjern valgt", command=lambda: fjern()).pack(side=tk.LEFT, expand=True, fill=tk.X)
    ttk.Button(knapper, text="Tøm", command=lambda: (intervaller.clear(), vis_intervaller())).pack(
        side=tk.LEFT, expand=True, fill=tk.X)

    ttk.Separator(panel).pack(fill=tk.X, pady=5)
    modus_var = tk.StringVar(value="side")
    ttk.Radiobutton(panel, text="Side om side", variable=modus_var, value="side").pack(anchor="w")
    ttk.Radiobutton(panel, text="Overlagt (tid fra intervallstart)", variable=modus_var, value="over").pack(anchor="w")
    valg = ttk.Frame(panel)
    valg.pack(fill=tk.X)
    delt_y = tk.BooleanVar(value=True)
    ttk.Checkbutton(valg, text="Felles y-akse", variable=delt_y).pack(side=tk.LEFT)
    snitt_var = tk.BooleanVar(value=True)
    ttk.Checkbutton(valg, text="Vis snittlinje", variable=snitt_var).pack(side=tk.LEFT, padx=(8, 0))
    ttk.Button(panel, text="▶ Plot", command=lambda: plot()).pack(fill=tk.X, pady=(6, 0))
    ttk.Button(panel, text="🎞 Video-sammenligning …", command=lambda: aapne_video()).pack(fill=tk.X, pady=(4, 0))

    hoyre = ttk.Frame(rot)
    hoyre.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
    fig = Figure(figsize=(9, 5), dpi=100)
    lerret = FigureCanvasTkAgg(fig, master=hoyre)
    verktoy = ttk.Frame(hoyre)
    NavigationToolbar2Tk(lerret, verktoy).update()

    tabell = ttk.Treeview(hoyre, columns=("intervall", "kolonne", "n", "snitt", "sd", "min", "maks"),
                          show="headings", height=5)
    for c, b in zip(tabell["columns"], (110, 180, 60, 80, 80, 80, 80)):
        tabell.heading(c, text=c)
        tabell.column(c, width=b, anchor="center")
    tabell.pack(side=tk.BOTTOM, fill=tk.X)
    verktoy.pack(side=tk.BOTTOM, fill=tk.X)
    lerret.get_tk_widget().pack(side=tk.TOP, fill=tk.BOTH, expand=True)

    intervaller = []

    def velg_fil(sti=None):
        sti = sti or filedialog.askopenfilename(filetypes=[("Excel", "*.xlsx *.xlsm *.xls"), ("Alle", "*.*")])
        if not sti:
            return
        try:
            navn = ark_navn(sti)
        except Exception as e:
            messagebox.showerror("Feil", f"Kunne ikke åpne fila:\n{e}")
            return
        tilstand["sti"] = sti
        filtekst.set(os.path.basename(sti))
        ark_boks["values"] = navn
        ark_var.set(navn[0])
        last_ark()

    def last_ark():
        try:
            df = les_excel(tilstand["sti"], ark_var.get())
        except Exception as e:
            messagebox.showerror("Feil", f"Kunne ikke lese arket:\n{e}")
            return
        tilstand["df"] = df
        tid_boks["values"] = list(df.columns)
        tid_var.set(gjett_tidskolonne(df))
        oppdater_tidsinfo()

    def oppdater_tidsinfo():
        df = tilstand["df"]
        if df is None:
            return
        try:
            t, enhet = tid_i_minutter(df[tid_var.get()], enhet_var.get())
            tidsinfo.set(f"Tolket som {enhet}: {fmt_intervall(t.min(), t.max())} ({t.notna().sum()} rader)")
        except Exception as e:
            tidsinfo.set(f"Kan ikke tolke tidskolonnen: {e}")
        kol_liste.delete(0, tk.END)
        for c in df.columns:
            if c != tid_var.get() and pd.api.types.is_numeric_dtype(pd.to_numeric(df[c], errors="coerce")) \
                    and pd.to_numeric(df[c], errors="coerce").notna().any():
                kol_liste.insert(tk.END, c)
        if kol_liste.size():
            kol_liste.selection_set(0)

    def aktuell_info():
        df = tilstand["df"]
        if df is None:
            return None
        try:
            t, enhet = tid_i_minutter(df[tid_var.get()], enhet_var.get())
            return tidsinfo(t, enhet)
        except Exception:
            return None

    def vis_intervaller():
        int_liste.delete(0, tk.END)
        for a, b in intervaller:
            int_liste.insert(tk.END, f"{fmt_tid(a)}  –  {fmt_tid(b)}")

    def legg_til():
        try:
            intervaller.extend(tolk_intervaller(f"{start_var.get()}-{slutt_var.get()}", aktuell_info()))
        except ValueError as e:
            messagebox.showwarning("Intervall", str(e))
            return
        start_var.set("")
        slutt_var.set("")
        vis_intervaller()

    def legg_til_flere():
        try:
            intervaller.extend(tolk_intervaller(flere_var.get(), aktuell_info()))
        except ValueError as e:
            messagebox.showwarning("Intervall", str(e))
            return
        flere_var.set("")
        vis_intervaller()

    def fjern():
        for i in reversed(int_liste.curselection()):
            del intervaller[i]
        vis_intervaller()

    def plot():
        df = tilstand["df"]
        if df is None:
            messagebox.showinfo("Plot", "Åpne en Excel-fil først.")
            return
        t, _ = tid_i_minutter(df[tid_var.get()], enhet_var.get())
        kolonner = [kol_liste.get(i) for i in kol_liste.curselection()]
        stat = tegn(fig, df, t, kolonner, intervaller, modus_var.get(), delt_y.get(), snitt_var.get())
        lerret.draw()
        tabell.delete(*tabell.get_children())
        for s in stat:
            tabell.insert("", tk.END, values=(s["intervall"], s["kolonne"], s["n"],
                                              *(f"{s[k]:.2f}" for k in ("snitt", "sd", "min", "maks"))))

    def aapne_video():
        try:
            import video_sammenligning
        except ImportError as e:
            messagebox.showerror("Video", f"Fant ikke video_sammenligning.py eller opencv:\n{e}\n\n"
                                          "Legg video_sammenligning.py i samme mappe, og installer opencv "
                                          "(pip install opencv-python) om nødvendig.")
            return
        video_sammenligning.start(master=rot, init=dict(
            data_sti=tilstand["sti"], ark=ark_var.get(), tidskolonne=tid_var.get(), enhet=enhet_var.get(),
            kolonner=[kol_liste.get(i) for i in kol_liste.curselection()], intervaller=list(intervaller)))

    tegn(fig, pd.DataFrame(), pd.Series(dtype=float), [], [])
    lerret.draw()

    if startfil is None:
        her = os.path.dirname(os.path.abspath(__file__))
        for kandidat in (STANDARD_FIL, STANDARD_FIL.replace(".xlsx", ".xls"), STANDARD_FIL.replace(".xlsx", ".xlsm")):
            if os.path.exists(os.path.join(her, kandidat)):
                startfil = os.path.join(her, kandidat)
                break
    if startfil:
        rot.after(100, lambda: velg_fil(startfil))

    rot.mainloop()


if __name__ == "__main__":
    start_gui(sys.argv[1] if len(sys.argv) > 1 else None)
