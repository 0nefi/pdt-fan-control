# ------------------------------------------------------------
# Video reading and synchronised playback of several videos
# The Video class is used by rec_synk.py and gcode_lag.py.
# ------------------------------------------------------------


import os
import sys
import time
import queue
import hashlib
import threading

import numpy as np
import cv2

VIDEO_ENDELSER = (".mp4", ".avi", ".mkv", ".mov", ".wmv", ".m4v", ".mpg", ".mpeg")
TERSKEL = 2.0
SMAA_BREDDE = 320


# ------------------------------------------------------------
# Video reading
# ------------------------------------------------------------
# Reads frames from a video file by index
class Video:
    def __init__(self, sti):
        self.sti = sti
        self.navn = os.path.basename(sti)
        self.cap = cv2.VideoCapture(sti)
        if not self.cap.isOpened():
            raise IOError(f"Kunne ikke åpne videoen:\n{sti}")
        fps = self.cap.get(cv2.CAP_PROP_FPS)
        self.fps_gjettet = not (fps and 0 < fps < 1000)
        self.fps = 25.0 if self.fps_gjettet else float(fps)
        self.n = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self.bredde = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.hoyde = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        kode = int(self.cap.get(cv2.CAP_PROP_FOURCC))
        self.kodek = "".join(chr((kode >> 8 * i) & 0xFF) for i in range(4)).strip("\x00 ") or "?"
        self.storrelse = os.path.getsize(sti)
        self.varighet = self.n / self.fps if self.n > 0 else float("nan")
        self._pos = 0
        self._siste_idx = -1
        self._siste = None

    def bilde(self, idx):
        if idx < 0 or (self.n > 0 and idx >= self.n):
            return None
        if idx == self._siste_idx:
            return self._siste
        hopp = idx - self._pos
        if 0 <= hopp <= 30:
            for _ in range(hopp):
                self.cap.grab()
        else:
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ok, b = self.cap.read()
        if not ok:
            self._pos = -10 ** 9
            return None
        self._pos = idx + 1
        self._siste_idx, self._siste = idx, b
        return b

    def lukk(self):
        self.cap.release()


# ------------------------------------------------------------
# Frame comparison
# ------------------------------------------------------------
def smaa_gra(b, bredde=SMAA_BREDDE, hoyde=None):
    g = cv2.cvtColor(b, cv2.COLOR_BGR2GRAY) if b.ndim == 3 else b
    if hoyde is None:
        hoyde = max(1, round(g.shape[0] * bredde / g.shape[1]))
    return cv2.resize(g, (bredde, hoyde), interpolation=cv2.INTER_AREA).astype(np.int16)


# Mean difference between two frames
def avvik(a, b):
    if a is None or b is None:
        return float("nan")
    ga = smaa_gra(a)
    gb = smaa_gra(b, ga.shape[1], ga.shape[0])
    return float(np.mean(np.abs(ga - gb)))


def forskjellsbilde(ref, b, forsterkning=4):
    if ref is None or b is None:
        return None
    if b.shape != ref.shape:
        b = cv2.resize(b, (ref.shape[1], ref.shape[0]))
    d = cv2.cvtColor(cv2.absdiff(ref, b), cv2.COLOR_BGR2GRAY)
    d = cv2.convertScaleAbs(d, alpha=forsterkning)
    return cv2.applyColorMap(d, cv2.COLORMAP_INFERNO)


def md5(sti, avbryt, rapport=None):
    h = hashlib.md5()
    tot, lest = os.path.getsize(sti), 0
    with open(sti, "rb") as f:
        while True:
            if avbryt.is_set():
                return None
            blokk = f.read(8 * 1024 * 1024)
            if not blokk:
                break
            h.update(blokk)
            lest += len(blokk)
            if rapport:
                rapport(lest / max(tot, 1))
    return h.hexdigest()


def lysstyrke_serie(sti, n_bilder, avbryt=None):
    cap = cv2.VideoCapture(sti)
    ut = []
    for _ in range(n_bilder):
        if avbryt is not None and avbryt.is_set():
            break
        ok, b = cap.read()
        if not ok:
            break
        ut.append(float(smaa_gra(b, 64).mean()))
    cap.release()
    return np.array(ut)


# Frame offset between two videos
def finn_forskyvning(ref, annen, maks=250):
    if len(ref) < 20 or len(annen) < 20:
        return 0, float("nan")
    beste, beste_k = None, 0
    for k in range(-maks, maks + 1):
        i0 = max(0, -k)
        i1 = min(len(ref), len(annen) - k)
        if i1 - i0 < max(20, len(ref) // 3):
            continue
        a = ref[i0:i1]
        b = annen[i0 + k:i1 + k]
        a = a - a.mean()
        b = b - b.mean()
        nevner = np.sqrt((a * a).sum() * (b * b).sum())
        r = (a * b).sum() / nevner if nevner > 0 else 0.0
        if beste is None or r > beste:
            beste, beste_k = r, k
    return beste_k, beste


def sammenlign_egenskaper(videoer):
    linjer = []

    def lik(verdier):
        return all(v == verdier[0] for v in verdier)

    for tittel, verdier in (("Oppløsning", [f"{v.bredde}×{v.hoyde}" for v in videoer]),
                            ("Bilder/s", [f"{v.fps:g}" for v in videoer]),
                            ("Antall bilder", [str(v.n) for v in videoer]),
                            ("Kodek", [v.kodek for v in videoer]),
                            ("Filstørrelse", [f"{v.storrelse / 1e6:.1f} MB" for v in videoer])):
        linjer.append(f"{'✓' if lik(verdier) else '✗'} {tittel}: {' / '.join(verdier)}")
    return linjer


# Compares the videos frame by frame
def skann(stier, forskyvninger, steg, avbryt, ko):
    try:
        storrelser = [os.path.getsize(s) for s in stier]
        hasher = []
        if all(s == storrelser[0] for s in storrelser):
            for i, s in enumerate(stier):
                hasher.append(md5(s, avbryt, lambda a, i=i: ko.put(
                    ("fremdrift", (i + a) / len(stier) * 0.2, f"Sjekker filinnhold (MD5) {i + 1}/{len(stier)} …"))))
                if avbryt.is_set():
                    ko.put(("avbrutt", None))
                    return
            if all(h == hasher[0] for h in hasher) and all(f == 0 for f in forskyvninger[1:]):
                ko.put(("ferdig", dict(byte_like=True, hasher=hasher)))
                return

        caps = [cv2.VideoCapture(s) for s in stier]
        n = [int(c.get(cv2.CAP_PROP_FRAME_COUNT)) for c in caps]
        fps = caps[0].get(cv2.CAP_PROP_FPS) or 25.0
        rel = [f - forskyvninger[0] for f in forskyvninger]
        p_start = max([0] + [-r for r in rel])
        p_slutt = min(n[k] - rel[k] for k in range(len(stier)))
        if p_slutt <= p_start:
            ko.put(("feil", "Videoene overlapper ikke med valgt forskyvning."))
            return
        pos = [0] * len(stier)
        p_liste, avvik_liste, svikt = [], [[] for _ in stier[1:]], []
        t0 = time.time()
        for p in range(p_start, p_slutt, steg):
            if avbryt.is_set():
                break
            bilder = []
            for k, c in enumerate(caps):
                mal = p + rel[k]
                hopp = mal - pos[k]
                if 0 <= hopp <= 60:
                    for _ in range(hopp):
                        c.grab()
                else:
                    c.set(cv2.CAP_PROP_POS_FRAMES, mal)
                ok, b = c.read()
                pos[k] = mal + 1 if ok else -10 ** 9
                bilder.append(b if ok else None)
            if any(b is None for b in bilder):
                svikt.append(p)
                continue
            ref = smaa_gra(bilder[0])
            p_liste.append(p)
            for k, b in enumerate(bilder[1:]):
                g = smaa_gra(b, ref.shape[1], ref.shape[0])
                avvik_liste[k].append(float(np.mean(np.abs(ref - g))))
            if len(p_liste) % 25 == 0:
                andel = (p - p_start) / max(1, p_slutt - p_start)
                fart = len(p_liste) / max(time.time() - t0, 1e-6)
                igjen = (p_slutt - p) / steg / max(fart, 1e-6)
                ko.put(("fremdrift", 0.2 + 0.8 * andel if hasher else andel,
                        f"Bilde {p} av {p_slutt}  ({fart:.0f} bilder/s, ca. {igjen / 60:.1f} min igjen)"))
        for c in caps:
            c.release()
        ko.put(("ferdig", dict(byte_like=False, hasher=hasher, p=np.array(p_liste), fps=fps,
                               avvik=[np.array(a) for a in avvik_liste], svikt=svikt, steg=steg,
                               avbrutt=avbryt.is_set(), p_start=p_start, p_slutt=p_slutt)))
    except Exception as e:
        ko.put(("feil", str(e)))


# Text summary of the comparison
def konklusjon(res, navn):
    if res.get("byte_like"):
        return ["✓ Filene er byte-identiske (samme MD5). Videoene er helt like."]
    linjer = []
    if res.get("avbrutt"):
        linjer.append("(Avbrutt – resultatet gjelder bare delen som ble sjekket.)")
    p, fps = res["p"], res["fps"]
    dekning = f"{len(p)} bilder sjekket" + (f" (hvert {res['steg']}.)" if res["steg"] > 1 else "")
    linjer.append(dekning + f", bilde {res['p_start']}–{res['p_slutt'] - 1} i {navn[0]}.")
    for k, a in enumerate(res["avvik"]):
        if not len(a):
            continue
        over = np.nonzero(a > TERSKEL)[0]
        if a.max() == 0:
            dom = "✓ identiske bilder"
        elif len(over) == 0:
            dom = f"✓ like (maks avvik {a.max():.2f} < {TERSKEL:g}, bare små kodingsforskjeller)"
        else:
            forste = p[over[0]]
            dom = (f"✗ ULIKE i {len(over)} av {len(a)} bilder – første ved bilde {forste} "
                   f"({fmt_tid(forste / fps)}), maks avvik {a.max():.1f}")
        linjer.append(f"{navn[k + 1]} mot {navn[0]}: {dom}. Snitt avvik {a.mean():.2f}.")
    if res.get("svikt"):
        linjer.append(f"Merk: {len(res['svikt'])} bilder kunne ikke leses i minst én video.")
    return linjer


def fmt_tid(s):
    if s is None or s != s:
        return "–"
    m, sek = divmod(max(s, 0.0), 60)
    return f"{int(m)}:{sek:05.2f}"


# ------------------------------------------------------------
# User interface
# ------------------------------------------------------------
def start(stier=None):
    import tkinter as tk
    from tkinter import ttk, filedialog, messagebox
    from PIL import Image, ImageTk

    rot = tk.Tk()
    rot.title("Tre videoer – synkron sammenligning")
    rot.geometry("1500x820")
    rot.minsize(900, 550)

    S = dict(videoer=[], t=0.0, spiller=False, sist=None, jobb=None, foto=[], fra_glider=False,
             maks=0.0, fps=25.0)

    topp = ttk.Frame(rot, padding=(6, 6))
    topp.pack(side=tk.TOP, fill=tk.X)
    ttk.Button(topp, text="Åpne videoer …", command=lambda: velg_videoer()).pack(side=tk.LEFT)
    ttk.Button(topp, text="Finn forskyvning", command=lambda: auto_forskyvning()).pack(side=tk.LEFT, padx=4)
    ttk.Separator(topp, orient=tk.VERTICAL).pack(side=tk.LEFT, fill=tk.Y, padx=6)
    ttk.Button(topp, text="Sjekk om like …", command=lambda: start_skann()).pack(side=tk.LEFT)
    ttk.Label(topp, text="  sjekk").pack(side=tk.LEFT)
    steg_var = tk.StringVar(value="hvert bilde")
    ttk.Combobox(topp, textvariable=steg_var, width=14, state="readonly",
                 values=["hvert bilde", "hvert 5. bilde", "hvert 25. bilde"]).pack(side=tk.LEFT, padx=4)
    ttk.Separator(topp, orient=tk.VERTICAL).pack(side=tk.LEFT, fill=tk.Y, padx=6)
    vis_forskjell = tk.BooleanVar(value=False)
    ttk.Checkbutton(topp, text="Vis forskjell mot video 1", variable=vis_forskjell,
                    command=lambda: oppdater()).pack(side=tk.LEFT)

    kontroll = ttk.Frame(rot, padding=(6, 4))
    kontroll.pack(side=tk.BOTTOM, fill=tk.X)
    egenskaper = tk.StringVar(value="Åpne 2–4 videoer for å starte.")
    ttk.Label(rot, textvariable=egenskaper, justify=tk.LEFT, padding=(8, 2)).pack(side=tk.BOTTOM, fill=tk.X)

    def knapp(tekst, cmd, bredde=4):
        ttk.Button(kontroll, text=tekst, width=bredde, command=cmd).pack(side=tk.LEFT, padx=1)

    knapp("⏮", lambda: sett_t(0))
    knapp("−1 s", lambda: sett_t(S["t"] - 1), 5)
    knapp("◀|", lambda: sett_t(S["t"] - 1 / S["fps"]))
    spill_knapp = ttk.Button(kontroll, text="▶", width=4, command=lambda: spill_pause())
    spill_knapp.pack(side=tk.LEFT, padx=1)
    knapp("|▶", lambda: sett_t(S["t"] + 1 / S["fps"]))
    knapp("+1 s", lambda: sett_t(S["t"] + 1), 5)
    hast_var = tk.StringVar(value="1x")
    ttk.Combobox(kontroll, textvariable=hast_var, width=6, state="readonly",
                 values=["0.25x", "0.5x", "1x", "2x", "4x", "8x"]).pack(side=tk.LEFT, padx=6)
    glider = ttk.Scale(kontroll, from_=0, to=1, orient=tk.HORIZONTAL,
                       command=lambda v: (None if S["fra_glider"] else sett_t(float(v))))
    glider.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=6)
    tid_tekst = tk.StringVar(value="0:00.00 / 0:00.00")
    ttk.Label(kontroll, textvariable=tid_tekst, width=20).pack(side=tk.LEFT)

    rutenett = ttk.Frame(rot)
    rutenett.pack(side=tk.TOP, fill=tk.BOTH, expand=True)

    def velg_videoer(liste=None):
        liste = liste or filedialog.askopenfilenames(
            parent=rot, title="Velg 2–4 videoer (Ctrl-klikk). Den første er referansen.",
            filetypes=[("Video", " ".join("*" + e for e in VIDEO_ENDELSER)), ("Alle", "*.*")])
        liste = list(liste)
        if not liste:
            return
        if len(liste) < 2:
            messagebox.showinfo("Videoer", "Velg minst to videoer.", parent=rot)
            return
        if len(liste) > 4:
            messagebox.showinfo("Videoer", "Viser de fire første.", parent=rot)
            liste = liste[:4]
        nye = []
        try:
            for s in liste:
                nye.append(Video(s))
        except Exception as e:
            for v in nye:
                v.lukk()
            messagebox.showerror("Feil", str(e), parent=rot)
            return
        stopp()
        for v in S["videoer"]:
            v.lukk()
        S["videoer"] = nye
        S["fps"] = nye[0].fps
        S["maks"] = max(v.varighet for v in nye)
        S["t"] = 0.0
        glider.configure(to=S["maks"])
        bygg_rutenett()
        egenskaper.set("\n".join(sammenlign_egenskaper(nye)))
        rot.after(100, oppdater)

    def bygg_rutenett():
        for w in rutenett.winfo_children():
            w.destroy()
        S["ruter"] = []
        for i, v in enumerate(S["videoer"]):
            r = ttk.Frame(rutenett, padding=3)
            r.grid(row=0, column=i, sticky="nsew")
            rutenett.columnconfigure(i, weight=1, uniform="v")
            tittel = f"{i + 1}: {v.navn}" + ("  (referanse)" if i == 0 else "")
            ttk.Label(r, text=tittel, font=("TkDefaultFont", 10, "bold")).pack(anchor="w")
            ttk.Label(r, foreground="gray",
                      text=f"{v.bredde}×{v.hoyde}, {v.fps:g} b/s{' (gjettet)' if v.fps_gjettet else ''}, "
                           f"{v.n} bilder, {fmt_tid(v.varighet)}, {v.kodek}").pack(anchor="w")
            bilde = tk.Label(r, bg="black")
            bilde.pack(fill=tk.BOTH, expand=True)
            status = tk.StringVar()
            ttk.Label(r, textvariable=status).pack(anchor="w")
            rad = ttk.Frame(r)
            rad.pack(anchor="w")
            ttk.Label(rad, text="Forskyvning [bilder]").pack(side=tk.LEFT)
            off = tk.StringVar(value="0")
            for d in (-10, -1):
                ttk.Button(rad, text=f"{d:+d}", width=4,
                           command=lambda d=d, o=off: (o.set(str(les_int(o) + d)), oppdater())).pack(side=tk.LEFT)
            felt = ttk.Entry(rad, textvariable=off, width=6, justify="center")
            felt.pack(side=tk.LEFT, padx=2)
            felt.bind("<Return>", lambda e: oppdater())
            for d in (1, 10):
                ttk.Button(rad, text=f"{d:+d}", width=4,
                           command=lambda d=d, o=off: (o.set(str(les_int(o) + d)), oppdater())).pack(side=tk.LEFT)
            S["ruter"].append(dict(bilde=bilde, status=status, off=off))
        rutenett.rowconfigure(0, weight=1)
        S["foto"] = [None] * len(S["videoer"])

    def les_int(var):
        try:
            return int(float(var.get().replace(",", ".")))
        except ValueError:
            return 0

    def forskyvninger():
        return [les_int(r["off"]) for r in S.get("ruter", [])]

    def vis(i, bgr):
        lb = S["ruter"][i]["bilde"]
        bw, bh = max(lb.winfo_width(), 40), max(lb.winfo_height(), 40)
        if bgr is None:
            rgb = np.zeros((bh, bw, 3), np.uint8)
            cv2.putText(rgb, "utenfor video", (10, bh // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200, 200, 200), 1)
        else:
            h, w = bgr.shape[:2]
            s = min(bw / w, bh / h)
            if abs(s - 1) > 0.01:
                bgr = cv2.resize(bgr, (max(1, int(w * s)), max(1, int(h * s))), interpolation=cv2.INTER_AREA)
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        foto = ImageTk.PhotoImage(Image.fromarray(rgb))
        lb.configure(image=foto)
        S["foto"][i] = foto

    def oppdater():
        vids = S["videoer"]
        if not vids:
            return
        S["t"] = min(max(S["t"], 0.0), S["maks"])
        off = forskyvninger()
        bilder, idx = [], []
        for v, o in zip(vids, off):
            i = int(S["t"] * v.fps + 1e-6) + o
            idx.append(i)
            bilder.append(v.bilde(i))
        ref = bilder[0]
        for i, (v, b) in enumerate(zip(vids, bilder)):
            if i == 0:
                vis(0, b)
                S["ruter"][0]["status"].set(f"bilde {idx[0]}   t = {fmt_tid(idx[0] / v.fps)}")
                continue
            a = avvik(ref, b)
            vis(i, forskjellsbilde(ref, b) if vis_forskjell.get() and b is not None and ref is not None else b)
            dom = "" if a != a else ("  ✓ identisk" if a == 0 else ("  ✓ likt" if a < TERSKEL else "  ✗ ULIKT"))
            S["ruter"][i]["status"].set(
                f"bilde {idx[i]}   t = {fmt_tid(idx[i] / v.fps)}   avvik mot 1: "
                f"{'–' if a != a else f'{a:.2f}'}{dom}")
        S["fra_glider"] = True
        glider.set(S["t"])
        S["fra_glider"] = False
        tid_tekst.set(f"{fmt_tid(S['t'])} / {fmt_tid(S['maks'])}")

    def sett_t(t):
        S["t"] = t
        oppdater()

    def spill_pause():
        if S["spiller"]:
            stopp()
        elif S["videoer"]:
            if S["t"] >= S["maks"]:
                S["t"] = 0.0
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
        brukt = time.perf_counter() - na
        S["jobb"] = rot.after(max(1, int(1000 / min(S["fps"], 30) - brukt * 1000)), tikk)

    def tast(e, fn):
        if not isinstance(rot.focus_get(), (ttk.Entry, tk.Entry, ttk.Combobox)):
            fn()

    rot.bind("<space>", lambda e: tast(e, spill_pause))
    rot.bind("<Left>", lambda e: tast(e, lambda: sett_t(S["t"] - 1 / S["fps"])))
    rot.bind("<Right>", lambda e: tast(e, lambda: sett_t(S["t"] + 1 / S["fps"])))
    rot.bind("<Shift-Left>", lambda e: tast(e, lambda: sett_t(S["t"] - 1)))
    rot.bind("<Shift-Right>", lambda e: tast(e, lambda: sett_t(S["t"] + 1)))

    def kjor_i_bakgrunn(tittel, maal, args, ferdig):
        avbryt = threading.Event()
        ko = queue.Queue()
        dlg = tk.Toplevel(rot)
        dlg.title(tittel)
        dlg.transient(rot)
        pb = ttk.Progressbar(dlg, length=420, mode="determinate", maximum=1.0)
        pb.pack(padx=12, pady=(12, 4))
        txt = tk.StringVar(value="Starter …")
        ttk.Label(dlg, textvariable=txt).pack(padx=12)
        ttk.Button(dlg, text="Avbryt", command=avbryt.set).pack(pady=8)
        threading.Thread(target=maal, args=(*args, avbryt, ko), daemon=True).start()

        def les():
            try:
                while True:
                    melding = ko.get_nowait()
                    if melding[0] == "fremdrift":
                        pb.configure(value=melding[1])
                        txt.set(melding[2])
                    else:
                        dlg.destroy()
                        if melding[0] == "feil":
                            messagebox.showerror(tittel, melding[1], parent=rot)
                        elif melding[0] == "ferdig":
                            ferdig(melding[1])
                        return
            except queue.Empty:
                pass
            rot.after(100, les)

        rot.after(100, les)

    def auto_forskyvning():
        if len(S["videoer"]) < 2:
            return
        stopp()
        n = int(60 * S["fps"])

        def jobb(stier, avbryt, ko):
            serier = []
            for i, s in enumerate(stier):
                ko.put(("fremdrift", i / len(stier), f"Leser første minutt av video {i + 1} …"))
                serier.append(lysstyrke_serie(s, n, avbryt))
                if avbryt.is_set():
                    ko.put(("avbrutt", None))
                    return
            ko.put(("ferdig", [finn_forskyvning(serier[0], x) for x in serier[1:]]))

        def ferdig(res):
            tekst = []
            for i, (k, r) in enumerate(res, start=2):
                if r != r or r < 0.5:
                    tekst.append(f"Video {i}: fant ingen sikker forskyvning (korrelasjon {r:.2f}) – uendret.")
                else:
                    S["ruter"][i - 1]["off"].set(str(k))
                    tekst.append(f"Video {i}: forskyvning {k:+d} bilder (korrelasjon {r:.3f}).")
            S["ruter"][0]["off"].set("0")
            oppdater()
            messagebox.showinfo("Forskyvning", "\n".join(tekst), parent=rot)

        kjor_i_bakgrunn("Finn forskyvning", jobb, ([v.sti for v in S["videoer"]],), ferdig)

    def start_skann():
        if len(S["videoer"]) < 2:
            messagebox.showinfo("Sjekk", "Åpne minst to videoer først.", parent=rot)
            return
        stopp()
        steg = {"hvert bilde": 1, "hvert 5. bilde": 5, "hvert 25. bilde": 25}[steg_var.get()]
        kjor_i_bakgrunn("Sjekker om videoene er like", skann,
                        ([v.sti for v in S["videoer"]], forskyvninger(), steg), vis_resultat)

    def vis_resultat(res):
        from matplotlib.figure import Figure
        from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
        navn = [f"{i + 1}: {v.navn}" for i, v in enumerate(S["videoer"])]
        linjer = konklusjon(res, navn)
        vindu = tk.Toplevel(rot)
        vindu.title("Resultat – er videoene like?")
        vindu.geometry("1000x620")
        ttk.Label(vindu, text="\n".join(linjer), justify=tk.LEFT, padding=10,
                  font=("TkDefaultFont", 10)).pack(fill=tk.X)
        if res.get("byte_like") or not len(res.get("p", [])):
            vindu.geometry("700x160")
            return
        fig = Figure(figsize=(9, 4.5), dpi=100, layout="constrained")
        ax = fig.add_subplot(111)
        t = res["p"] / res["fps"] / 60
        for k, a in enumerate(res["avvik"]):
            ax.plot(t, a, lw=0.9, label=f"{navn[k + 1]} mot 1")
        ax.axhline(TERSKEL, color="red", ls="--", lw=0.8, label=f"terskel {TERSKEL:g}")
        ax.set_xlabel("Tid i video 1 [min]")
        ax.set_ylabel("Avvik mot video 1 (0–255)")
        ax.set_title("Klikk i grafen for å hoppe dit i videoene", fontsize=9)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
        lerret = FigureCanvasTkAgg(fig, master=vindu)
        NavigationToolbar2Tk(lerret, vindu).update()
        lerret.get_tk_widget().pack(fill=tk.BOTH, expand=True)

        def klikk(e):
            if e.inaxes is ax and e.xdata is not None and lerret.toolbar.mode == "":
                sett_t(e.xdata * 60)

        lerret.mpl_connect("button_press_event", klikk)
        lerret.draw()

    def lukk():
        stopp()
        for v in S["videoer"]:
            v.lukk()
        rot.destroy()

    rot.protocol("WM_DELETE_WINDOW", lukk)
    if stier:
        rot.after(100, lambda: velg_videoer(stier))
    rot.mainloop()


if __name__ == "__main__":
    start(sys.argv[1:] or None)
