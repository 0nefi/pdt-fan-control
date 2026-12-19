# ------------------------------------------------------------
# Synchronises the video and the CSV log with the recording clock in the video
# The clock is read once per frame and stored in <video>_rec.csv.
# Run: python rec_synk.py
# ------------------------------------------------------------


import os
import re
import sys
import json
import base64
import time
import datetime as dt

import numpy as np
import pandas as pd
import cv2
from matplotlib.figure import Figure

HER = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HER)
from plot_intervaller import (tolk_intervaller, fmt_tid, fmt_intervall, sett_tidsakse,
                              gjett_tidskolonne, tid_i_minutter)
from tre_videoer import Video

ANTALL_PUNKTER = 3
LISTEFIL = os.path.join(HER, "forsok_rec.csv")
OPPSETTFIL = os.path.join(HER, "rec_oppsett.json")
GAMMELT_OPPSETT = os.path.join(HER, "uttrekk_oppsett.json")
VIDEO_ENDELSER = (".mp4", ".avi", ".mkv", ".mov", ".wmv", ".m4v", ".mpg", ".mpeg")
STANDARD_KOLONNER = ["control_temp", "box_cold", "fan_pwm"]
PUNKTFARGER = ["#d62728", "#2ca02c", "#9467bd", "#ff7f0e", "#17becf"]
FARGER = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b", "#e377c2", "#7f7f7f",
          "#bcbd22", "#17becf"]
NAN = float("nan")


# ------------------------------------------------------------
# File handling
# ------------------------------------------------------------
# Paths relative to the script folder
def relativ(sti):
    if not sti:
        return ""
    try:
        r = os.path.relpath(sti, HER)
        return sti if r.startswith("..") else r
    except ValueError:
        return sti


def absolutt(sti):
    if not sti:
        return ""
    return sti if os.path.isabs(sti) else os.path.normpath(os.path.join(HER, sti))


# Finds the video belonging to a log file
def finn_video_for(datasti):
    mappe, fil = os.path.split(datasti)
    stamme = os.path.splitext(fil)[0]
    hale = stamme.split("_", 1)[1].lower() if "_" in stamme else None
    beste = ""
    for f in sorted(os.listdir(mappe or ".")):
        s, e = os.path.splitext(f)
        if e.lower() not in VIDEO_ENDELSER:
            continue
        if s.lower() in (stamme.lower().replace("data", "video", 1), stamme.lower()):
            return os.path.join(mappe, f)
        if hale and "_" in s and s.split("_", 1)[1].lower() == hale:
            beste = os.path.join(mappe, f)
    return beste


# Reads the log (xlsx/csv) sorted by time
def les_data(sti):
    if sti.lower().endswith(".csv"):
        df = pd.read_csv(sti, sep=None, engine="python", dtype=str)
        for c in df.columns:
            tall = pd.to_numeric(df[c].str.replace(",", ".", regex=False), errors="coerce")
            if tall.notna().sum() >= 0.9 * df[c].notna().sum() and df[c].notna().any():
                df[c] = tall
    else:
        ark = pd.read_excel(sti, sheet_name=None)
        kandidater = [d for d in ark.values() if len(d)]
        if not kandidater:
            raise ValueError(f"Fant ingen data i {os.path.basename(sti)}")
        med_tid = [d for d in kandidater if "tid_s" in [str(c).strip() for c in d.columns]]
        df = max(med_tid or kandidater, key=len)
    df = df.dropna(axis=1, how="all").copy()
    df.columns = [str(c).strip() for c in df.columns]
    if "tid_s" in df.columns:
        t = pd.to_numeric(df["tid_s"], errors="coerce").to_numpy(dtype=float)
    else:
        tm, _ = tid_i_minutter(df[gjett_tidskolonne(df)])
        t = tm.to_numpy(dtype=float) * 60
    ok = ~np.isnan(t)
    df, t = df.loc[ok], t[ok]
    rekkefolge = np.argsort(t, kind="stable")
    return df.iloc[rekkefolge].reset_index(drop=True), t[rekkefolge]


def tallkolonner(df):
    return [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c]) and df[c].notna().any()]


def _tall(x):
    try:
        return float(str(x).replace(",", ".")) if str(x).strip() else NAN
    except ValueError:
        return NAN


def satt(x):
    return x == x


_KLOKKE_B64 = "BwYGBgcEBgYDBg0MBgQEI6vW170cCbKkMGbboCzYPQaOb9pJ2QoWnxbaUdUDak0S2k3YD6wHF9gv13txBkjZCLXYQjCopwcq2NrYqCEEBQcPEAQGBQgFCAUFBQYEBgUFBAQGBQQIBQUFBAQgq7cIBgU+yLzACAULjFZWvgYEEAUFVcAFBRIGBFTABgUUBwVXvwUHGQYGVb4GCAYXIWXCIB8Itdjb29rWBgcHBwcGCAcIBwcHCQYFBAYHBQUFBQUFDQsHBQMbntfRnRgGmKcbKrSKBr44BwZouAUFBQcGnJQFAwYIgMomCgcIhsoyBxoIhcwyBQYHhdNPHyAdJtnZ19ra2AUFCgYFBwgGBQYFBwYFBQMEBgUEAgUEBQMFBQYEwdnV2NahBBgdHVLTRAQEBCvJWAYEBB/EggYFBgRRtsvHRQUDBAUHcNAeSwMEBS7YKNVaCCCTvwtPwtfXqyYEAwYTDwQIBQcGBwUGBAcIBAcFCAUIBAgGCAUGBQYFCqTTEQUJCHS72hQGBzvKQNoUBhLBUCXaFQePjgcm2hZS0kU3T9tJd726vL/ZvQYICAYp2hUKCAgIJtYSCAcKCQkIBwgICQgIBwoECAMFBAYHBAUGBQcFBAVh1tXX2IQFe5AgHB0SBY92BQUFBQWkoJudZQwGo51EVL6QBgUFBgY82SB8CwYHMdoPz3wMGJ6tCje219SmHwYFBhENBQYGBgYHBwYHBgQIBQgGBwYHBgcKCAYGCAkqyT4HBwYOrIsGBxAHfLgRCAgbPtnWypciHL6mLi2btEbSIwcFFN5G2SAHBBTXC7eVGBWGwAcfpNTVqCcKBgYQEQgHCAkJCQkHCAQDAQcDCAMCCQMEAwMJBcTZ1tnWuAQeJCQhmJoFBgQEGM5CBAMCBmi6BAQGBAfBYggNBgNIzhAEIwQGon4EBgUELNQlBAQZA36ZBAIDBQMEBAQFBAQFBgUFBAQFBQMGAwIIBQIECgsHAwQurtPTqScGtn0LDoulCtQyAwVExgaSrUpQuX4DXNe5vddKLthCBAVU0mrKAwQEC9Uh1V4JB23TBkm+0tGyNQIGAxMMBAYGAwQEBAMDBgYFBgYFCAYDBg4LBQUFLqzY050dEMSIGCempULUEgYDPdZJ2BgGBEbZI7SiO0W+liQYhrzVzSMYBggmzFAIBwYIq40EBgcHaLsSBgUHCAoHCQsKCAkFCAQGCA=="
_RAD_B64 = "CwwMDA0MDAwLDAsKDQ4ODAsMDQ4PDg0MDQ0KCgsNDQ4OCg4PDAoKDAkkXINqOBILNMXXqtjaVgunxjALjNnLGdiKCxK+X9lB21QOVoYg2WLYSw2qLBraZ9hPNqkMHNhm2GqNTw0611bLsrsRDXDXMnXV2EJ1zKQNDovb2M6ZHggNDAwkDAsLDAsLDAoMCwwLCAsKCwwMCg0JDAwLCgoLCwsJCgoMCwwJCwkLDA0JCAoLCAoHCAkLCQsHCgwKCgoJCQsLBwYLCQoICwYMCggJCAoGFlxJDQgHCCSw3ZsKCApCy6+7mAsKCWGGEaubCAkJCQoIq5cJCQkJCQmsmQkKCQwICKuZBwkJCAoHrJgICgoJCQupmQkICS5JTLetSUoYi9nZ2djZ2FAJCQsJCQgHBwkICQgICAgJCwcJCAoJCQgHCAgICgcJCQgICQgHBgkICgoKDAsNCwoKCwsKCgoMCwoKCgwMCgsLCwsIBwsMCwoJCw4OCgoKCwkcWIJmLQ0JHbzLn8vSRAqKzCgMEra0C596CQwLeNYLCQoKCw6qtQsGCwoOgNlKCQoLDYrZYAsKCQyM214KCwoLjNdlDAkKC4jZnU5KSEkV1dva29ja2DoKCQkKDAoICQoIDAcICAoJCggMBwwJCgoKCgkMCQoJCgkJCgkICgsKCgsNDw4MDA4MCwwMDAsKDQwODw0NDgoODgwNDQwMDA0REAwODQ0OC0lwcG5xbloQg7SwsrXauAwMDgsPj8wzCg0LDXzTQAoODg1r11IPDAsOEtbcyJ4qDQwNJClUsMgWDQkNDg1E2kivPQwNC1LZQby9TC5cusMTLJzX2tWgJgwNCxAgDgkNDA0KCg4LDQ0KCQwLDA4MCgsMCgsMDAwKCwkMDAsODAoLCQkKCggLCgoMCgoLCAkKCgoKCAkLDAoICAkLCwcHCwoKCggHCwwJCgkNCBNWZhAJCQwJYNraHAoJCSrQntocCgoPr5VT2BkJCnnDGlDZGgpB1kQJUdkaCsJ9CgpQ2BwL16+qqbzZs4NxcXBylth7VAwLCAhT2BsJBwoJCk/XFwgKCAcKCQoJBwgKCQoJCAkICAgICAkKCgkICQsICgkJCwoJCAgICgoICQcJCQsKCgkLBwkJCQcICAoJCAgKCgwJCwgICAkHBQoGDAoLCgoOCiBebG9qbkgOPNi1srKygAtR2Q8JCwoKCWXKCgsKCQgJe8N9moxOCgiJ2JhtltqACSEtCgoKcdQrDAwJCgkw3E/XZAoKCVPZKpvKVipU0KsKFIvM1s6VFgsICQweDAgJCgkICAsJCQwLCAgJCQsICggKCAcJCggHCgoJCQgKCAoJCgoKDA0LCQkKCgoKBQkKDAsJBwwLCQgICQcKCwYMCwgICQkHDAgJDAgPByBoJg8HCQsNpb8WCwkJCm7VOAkLCAo41nEJCQoLGL3a1r6GHAh82opKZsy2EcyPBgoJOdhX2FwKCgkM0XTKhAkKCC7aTnXUcStMvrMUCHHA2cqaIQgHBwgdCwoICQgICQoICAoJCgcLBggIBgsKCAYIBgYICAgKBwkJCAkJCAoLDAwMDA0KCQwMDAsLCwsNDQoMDQsMCQgLCgsLCA0ODQwLCgsQB0xubW1ybmQOjLi1tbnL2RINCwwOCrOjDgsIDAo91ksMCgsLDpe9DQwJCwok1WkMCQwNCnjQFw0LDAsSy4QLCgwODFvYKwoMCwwMs50LDQ0JBzLXRw0KCgoOCQoKCgoLCQoICQoKCQoLCgkICggKCwkLDAoJCQkLCQsJCgoKCQsICQoLCwsKDAkKCgkICQsNCggJCgwLCwwKCwwJBwkLCgwKCQoNDAsICgwqWnxsOBAIP9C7jq7ZZwqkqRELCHvPDbSFCAgJUdgbdM9aKUy+pQoVxdnZ2to5Ca7CTCA5p8kh2EoJCAoc2F7aSwkKChzYXLLBSx46pswgJpLY2NGqLggICA0gEAgJCgkKCAoJCAoKCgsJCgkMCgkJBgkKCAkICAoJCAkJCwgLERESEhAPFRATEA8REQ8TDBAREhEOCxEMEBIQDA4SDA8QDhEWEwwREhAtZoloMQsORs7JoMfSUQrGrhYOGJzOGNxVEBIRSdpD3V0REA9O2UOuvSkSJbTFGC253cXc11gQEBU8btmWDxMODxOkwhcLEQsWa9pBEA8MEizWcw8QDxALEA4QEBEPCAsQCw4MDw8KCxMMDg8VCg8MDgoQDw8LEw4SDw4PDBIK"
_KLOKKE = np.frombuffer(base64.b64decode(_KLOKKE_B64), np.uint8).reshape(10, 13, 7).astype(np.float32)
_RADMAL = np.frombuffer(base64.b64decode(_RAD_B64), np.uint8).reshape(10, 21, 8).astype(np.float32)
KL_Y0, KL_Y1, KL_X, KL_W = 35, 48, (474, 481, 491, 498), 7
RAD_Y0, RAD_Y1, RAD_X0, RAD_DX, RAD_W = 114, 135, 121, 9, 8
LIKHET = 0.9


def _n(c):
    c = c - c.mean()
    s = float(np.sqrt((c * c).sum()))
    return c / s if s > 0 else c


_KLOKKE_N = np.stack([_n(m) for m in _KLOKKE])
_RADMAL_N = np.stack([_n(m) for m in _RADMAL])


# ------------------------------------------------------------
# Reading the recording clock in the video
# ------------------------------------------------------------
# Recording clock in the frame (seconds), or None
def les_klokke(bgr):
    if bgr is None or bgr.shape[0] < KL_Y1 or bgr.shape[1] < KL_X[-1] + KL_W:
        return None
    g = cv2.cvtColor(bgr[KL_Y0:KL_Y1, KL_X[0]:KL_X[-1] + KL_W], cv2.COLOR_BGR2GRAY).astype(np.float32)
    siffer = []
    for x in KL_X:
        c = g[:, x - KL_X[0]: x - KL_X[0] + KL_W]
        if c.max() < 110:
            return None
        sk = (_KLOKKE_N * _n(c)).sum(axis=(1, 2))
        d = int(np.argmax(sk))
        if sk[d] < LIKHET:
            return None
        siffer.append(d)
    mm, ss = siffer[0] * 10 + siffer[1], siffer[2] * 10 + siffer[3]
    return mm * 60 + ss if ss < 60 else None


# Row counter in the overlay, or None
def les_rader(bgr):
    if bgr is None or bgr.shape[0] < RAD_Y1:
        return None
    g = cv2.cvtColor(bgr[RAD_Y0:RAD_Y1, RAD_X0:RAD_X0 + RAD_DX * 7 + RAD_W], cv2.COLOR_BGR2GRAY).astype(np.float32)
    tall = ""
    for k in range(7):
        c = g[:, RAD_DX * k: RAD_DX * k + RAD_W]
        if c.shape[1] < RAD_W or c.max() < 120:
            break
        sk = (_RADMAL_N * _n(c)).sum(axis=(1, 2))
        d = int(np.argmax(sk))
        if sk[d] < 0.93:
            break
        tall += str(d)
    return int(tall) if tall else None


def rec_sti(videofil):
    return os.path.splitext(videofil)[0] + "_rec.csv" if videofil else ""


# Video start time from the file name
def videostart_fra_filnavn(videofil):
    m = re.search(r"(20\d{6})_(\d{6})", os.path.basename(videofil or ""))
    if not m:
        return None
    try:
        return dt.datetime.strptime(m.group(1) + m.group(2), "%Y%m%d%H%M%S")
    except ValueError:
        return None


# Offset between video and log from the file names
def forskyvning_fra_filnavn(videofil, df):
    start = videostart_fra_filnavn(videofil)
    if start is None or "timestamp_ms" not in df.columns or "tid_s" not in df.columns:
        return NAN
    ts = pd.to_numeric(df["timestamp_ms"], errors="coerce").to_numpy(float)
    tt = pd.to_numeric(df["tid_s"], errors="coerce").to_numpy(float)
    ok = ~(np.isnan(ts) | np.isnan(tt))
    if not ok.any():
        return NAN
    null_ms = np.median(ts[ok] - tt[ok] * 1000)
    null = dt.datetime.fromtimestamp(null_ms / 1000)
    return (null - start).total_seconds()


# Reads the clock in every frame and saves it
def lag_rec_synk(videofil, df, t_data, fremdrift=None, avbryt=None, radsteg=5):
    cap = cv2.VideoCapture(videofil)
    if not cap.isOpened():
        raise IOError(f"Kunne ikke åpne {videofil}")
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    klokke = np.full(max(n, 1), -1, np.int32)
    radpr = []
    i = 0
    while True:
        if avbryt is not None and avbryt.is_set():
            cap.release()
            return None
        ok, b = cap.read()
        if not ok:
            break
        if i >= len(klokke):
            klokke = np.concatenate([klokke, np.full(1000, -1, np.int32)])
        k = les_klokke(b)
        klokke[i] = -1 if k is None else k
        if i % radsteg == 0:
            r = les_rader(b)
            if r is not None:
                radpr.append((i, r))
        if fremdrift and i % 500 == 0:
            fremdrift(i / max(n, 1), f"Leser REC-klokke: bilde {i} av {n}")
        i += 1
    cap.release()
    klokke = klokke[:i]
    gyldig = np.nonzero(klokke >= 0)[0]
    if len(gyldig) < 50:
        raise ValueError("Fant ikke REC-klokka i videoen – er dette en video fra loggeren (1256×768)?")
    k = klokke[gyldig].astype(float)
    med = pd.Series(k).rolling(31, center=True, min_periods=1).median().to_numpy()
    godt = np.abs(k - med) <= 1
    bilder, sek = gyldig[godt], k[godt].astype(int)
    ankre_b, ankre_s = [], []
    for j in range(1, len(sek)):
        if sek[j] == sek[j - 1] + 1 and bilder[j] - bilder[j - 1] <= 3:
            ankre_b.append(bilder[j])
            ankre_s.append(sek[j])
    if len(ankre_b) < 2:
        raise ValueError("Fant for få sekundskifter i REC-klokka.")
    ab, as_ = np.array(ankre_b, float), np.array(ankre_s, float)

    dif = []
    for b_, r in radpr:
        if 1 <= r <= len(t_data) and ab[0] <= b_ <= ab[-1]:
            dif.append(np.interp(b_, ab, as_) - t_data[r - 1])
    radintervall = float(np.median(np.diff(t_data))) if len(t_data) > 1 else 0.08
    if dif:
        dif = np.array(dif)
        med = np.median(dif)
        dif = dif[np.abs(dif - med) < 2]
        fra_rader = float(np.median(dif) - radintervall / 2)
        spredning = float(np.percentile(dif, 90) - np.percentile(dif, 10))
    else:
        fra_rader, spredning = NAN, NAN
    fra_filnavn = forskyvning_fra_filnavn(videofil, df)
    forslag = fra_rader if satt(fra_rader) else fra_filnavn

    with open(rec_sti(videofil), "w", encoding="utf-8", newline="") as f:
        f.write(f"# REC-klokke lest {dt.datetime.now():%Y-%m-%d %H:%M} av rec_synk.py – {os.path.basename(videofil)}\n")
        f.write(f"# forskyvning_rader={fra_rader:.3f};forskyvning_filnavn={fra_filnavn:.3f};"
                f"spredning={spredning:.3f};bilder={i};klokke_lest={len(gyldig)}\n")
        f.write("bilde;rec_s\n")
        for b_, s_ in zip(ab, as_):
            f.write(f"{int(b_)};{int(s_)}\n")
    takt = []
    j = 0
    while j < len(as_) - 1:
        kk = np.searchsorted(as_, as_[j] + 30)
        if kk >= len(as_):
            break
        takt.append((ab[kk] - ab[j]) / (as_[kk] - as_[j]))
        j = kk
    return dict(fil=rec_sti(videofil), bilder=i, klokke_lest=len(gyldig), ankre=len(ab),
                fra_rader=fra_rader, fra_filnavn=fra_filnavn, spredning=spredning, forslag=forslag,
                fps_min=min(takt) if takt else NAN, fps_maks=max(takt) if takt else NAN)


# Loads a saved clock reading
def les_rec_synk(videofil):
    sti = rec_sti(videofil)
    if not sti or not os.path.exists(sti):
        return None
    info = {}
    with open(sti, encoding="utf-8") as f:
        for linje in f:
            if not linje.startswith("#"):
                break
            for del_ in linje[1:].split(";"):
                if "=" in del_:
                    k, v = del_.split("=", 1)
                    info[k.strip()] = _tall(v.strip())
    d = pd.read_csv(sti, sep=";", comment="#")
    b = d["bilde"].to_numpy(float)
    s = d["rec_s"].to_numpy(float)
    hold = np.concatenate([[True], (np.diff(s) > 0) & (np.diff(b) > 0)])
    return b[hold], s[hold], info


# ------------------------------------------------------------
# One print: log, video and offset
# ------------------------------------------------------------
class Forsok:

    def __init__(self, navn, datafil, videofil="", punkter=None, kommentar="", forskyvning=NAN):
        self.navn = navn
        self.datafil = datafil
        self.videofil = videofil
        p = list(punkter or [])
        self.punkter = (p + [NAN] * ANTALL_PUNKTER)[:ANTALL_PUNKTER]
        self.kommentar = kommentar or ""
        self.forskyvning = forskyvning
        self._data = None
        self._synk = False
        self._kart_for = None

    def data(self):
        if self._data is None:
            self._data = les_data(self.datafil)
        return self._data

    def synk(self):
        if self._synk is False:
            self._synk = les_rec_synk(self.videofil)
            if self._synk is not None and not satt(self.forskyvning):
                info = self._synk[2]
                self.forskyvning = next((info[k] for k in ("forskyvning_rader", "forskyvning_filnavn")
                                         if satt(info.get(k, NAN))), NAN)
        return self._synk

    def glem_synk(self):
        self._synk = False
        self._kart_for = None

    # Video frame <-> log time
    def kart(self):
        s = self.synk()
        if s is None or not satt(self.forskyvning):
            return None
        if self._kart_for != self.forskyvning:
            b, rec, _ = s
            self._kart = (b, rec - self.forskyvning)
            n = min(len(b) - 1, 40)
            self._r0 = (b[n] - b[0]) / max(rec[n] - rec[0], 1e-9)
            self._r1 = (b[-1] - b[-1 - n]) / max(rec[-1] - rec[-1 - n], 1e-9)
            self._kart_for = self.forskyvning
        return self._kart

    def rec_for_tid(self, t):
        return t + self.forskyvning if satt(self.forskyvning) else NAN

    def bilde_for_tid(self, t, video):
        k = self.kart()
        if k is None:
            return int(t * video.fps + 1e-6)
        b, tt = k
        if t < tt[0]:
            return int(round(b[0] + (t - tt[0]) * self._r0))
        if t > tt[-1]:
            return int(round(b[-1] + (t - tt[-1]) * self._r1))
        return int(np.interp(t, tt, b))

    def tid_for_bilde(self, bilde, video):
        k = self.kart()
        if k is None:
            return bilde / video.fps
        b, tt = k
        if bilde < b[0]:
            return tt[0] + (bilde - b[0]) / self._r0
        if bilde > b[-1]:
            return tt[-1] + (bilde - b[-1]) / self._r1
        return float(np.interp(bilde, b, tt))

    def video_tidsrom(self, video):
        return self.tid_for_bilde(0, video), self.tid_for_bilde(max(video.n - 1, 0), video)

    def snitt_fps(self, video):
        a, b = self.video_tidsrom(video)
        return (video.n - 1) / (b - a) if b > a else video.fps


# ------------------------------------------------------------
# Saving, extraction and export
# ------------------------------------------------------------
def les_liste(fil=LISTEFIL):
    if not os.path.exists(fil):
        gammel = os.path.join(HER, "forsok.csv")
        if not os.path.exists(gammel):
            return []
        d = pd.read_csv(gammel, sep=";", dtype=str, keep_default_na=False, encoding="utf-8-sig")
        return [Forsok(r["navn"], absolutt(r["datafil"]), absolutt(r.get("videofil", ""))) for _, r in d.iterrows()]
    d = pd.read_csv(fil, sep=";", dtype=str, keep_default_na=False, encoding="utf-8-sig")
    ut = []
    for _, r in d.iterrows():
        punkter = [_tall(r.get(f"punkt{i + 1}_s", "")) for i in range(ANTALL_PUNKTER)]
        ut.append(Forsok(r["navn"], absolutt(r["datafil"]), absolutt(r.get("videofil", "")), punkter,
                         r.get("kommentar", ""), _tall(r.get("forskyvning_s", ""))))
    return ut


def lagre_liste(liste, fil=LISTEFIL):
    rader = []
    for f in liste:
        r = dict(navn=f.navn, datafil=relativ(f.datafil), videofil=relativ(f.videofil),
                 forskyvning_s=f"{f.forskyvning:.3f}" if satt(f.forskyvning) else "")
        for i, p in enumerate(f.punkter):
            r[f"punkt{i + 1}_s"] = f"{p:.3f}" if satt(p) else ""
        r["kommentar"] = f.kommentar
        rader.append(r)
    kol = (["navn", "datafil", "videofil", "forskyvning_s"] + [f"punkt{i + 1}_s" for i in range(ANTALL_PUNKTER)]
           + ["kommentar"])
    pd.DataFrame(rader, columns=kol).to_csv(fil, sep=";", index=False, encoding="utf-8-sig")


def fmt_rec(s):
    if not satt(s):
        return "–"
    m, sek = divmod(max(s, 0.0), 60)
    return f"{int(m):02d}:{sek:04.1f}"


def etikett(punktnavn, a, b):
    return f"{punktnavn}  {fmt_intervall(a, b)}"


# Data around the chosen points
def trekk_ut(forsok, punkter_def, kolonner):
    rader, stat, hoppet = [], [], []
    rekkefolge = []
    for nr, navn, ivs in punkter_def:
        for a, b in ivs:
            rekkefolge.append(etikett(navn, a, b))
    for f in forsok:
        df, t = None, None
        for nr, navn, ivs in punkter_def:
            p = f.punkter[nr]
            if not satt(p):
                hoppet.append(f"{f.navn}: {navn} er ikke satt")
                continue
            if df is None:
                df, t = f.data()
            rel = t - p
            for a, b in ivs:
                m = (rel >= a * 60) & (rel <= b * 60)
                et = etikett(navn, a, b)
                d = pd.DataFrame({"forsok": f.navn, "punkt": navn, "intervall": fmt_intervall(a, b),
                                  "uttrekk": et, "t_etter_punkt_s": np.round(rel[m], 3), "tid_s": t[m],
                                  "rec_s": np.round(t[m] + f.forskyvning, 3) if satt(f.forskyvning) else np.nan})
                for k in kolonner:
                    d[k] = pd.to_numeric(df.loc[m, k], errors="coerce").to_numpy() if k in df.columns else np.nan
                rader.append(d)
                dekning = 0.0 if not m.any() else (rel[m].max() - rel[m].min()) / max((b - a) * 60, 1e-9)
                for k in kolonner:
                    y = d[k].dropna()
                    stat.append(dict(uttrekk=et, punkt=navn, intervall=fmt_intervall(a, b), kolonne=k,
                                     forsok=f.navn, punkt_tid_s=round(p, 3), n=len(y),
                                     snitt=y.mean() if len(y) else np.nan,
                                     sd=y.std() if len(y) > 1 else np.nan,
                                     min=y.min() if len(y) else np.nan, maks=y.max() if len(y) else np.nan,
                                     dekning_pst=round(100 * min(dekning, 1.0), 1)))
    data = pd.concat(rader, ignore_index=True) if rader else pd.DataFrame()
    stat = pd.DataFrame(stat)
    if len(stat):
        orden = {e: i for i, e in enumerate(rekkefolge)}
        rep = (stat.groupby(["uttrekk", "punkt", "intervall", "kolonne"], sort=False)
               .agg(antall_forsok=("snitt", "count"), snitt_av_snitt=("snitt", "mean"),
                    sd_mellom_forsok=("snitt", "std"), lavest_snitt=("snitt", "min"),
                    hoyest_snitt=("snitt", "max"))
               .reset_index())
        rep["spenn"] = rep["hoyest_snitt"] - rep["lavest_snitt"]
        rep["cv_pst"] = 100 * rep["sd_mellom_forsok"] / rep["snitt_av_snitt"].abs()
        rep = rep.sort_values("uttrekk", key=lambda s: s.map(orden), kind="stable").reset_index(drop=True)
    else:
        rep = pd.DataFrame()
    return data, stat, rep, hoppet


def arknavn(tekst, brukt):
    navn = re.sub(r"[\[\]:*?/\\]", ".", tekst).strip()[:31] or "Ark"
    base, i = navn, 2
    while navn in brukt:
        navn = f"{base[:28]} {i}"
        i += 1
    brukt.add(navn)
    return navn


# Writes the extracted data to Excel
def eksporter_excel(sti, forsok, punkter_def, punkttekster, kolonner, data, stat, rep):
    oppsett = []
    for f in forsok:
        r = dict(forsok=f.navn, datafil=f.datafil, videofil=f.videofil,
                 rec_minus_tid_s=round(f.forskyvning, 3) if satt(f.forskyvning) else None)
        for nr, navn, _ in punkter_def:
            r[f"{navn} tid_s"] = round(f.punkter[nr], 3) if satt(f.punkter[nr]) else None
        r["kommentar"] = f.kommentar
        oppsett.append(r)
    info = pd.DataFrame({"felt": ["Laget", "Kolonner", "Tidsreferanse"] + [f"Punkt: {n}" for _, n, _ in punkter_def],
                         "verdi": [dt.datetime.now().strftime("%Y-%m-%d %H:%M"), ", ".join(kolonner),
                                   "t_etter_punkt_s = tid_s − punktets tid_s; rec_s = tid_s + forskyvning "
                                   "(= REC-klokka i videoen)"]
                         + [f"intervall etter punktet: {t}" for t in punkttekster]})
    brukt = set()
    with pd.ExcelWriter(sti) as w:
        info.to_excel(w, sheet_name="Oppsett", index=False)
        pd.DataFrame(oppsett).to_excel(w, sheet_name="Oppsett", index=False, startrow=len(info) + 2)
        brukt.add("Oppsett")
        if len(rep):
            rep.round(3).to_excel(w, sheet_name=arknavn("Repeterbarhet", brukt), index=False)
        if len(stat):
            stat.round(3).to_excel(w, sheet_name=arknavn("Statistikk", brukt), index=False)
        if len(data):
            for et in data["uttrekk"].drop_duplicates():
                data[data["uttrekk"] == et].to_excel(w, sheet_name=arknavn(et, brukt), index=False)


# Plots the prints against each other
def tegn_sammenligning(fig, data, punkter_def, kolonner, navn):
    fig.clear()
    paneler = [(navn_p, a, b) for _, navn_p, ivs in punkter_def for a, b in ivs]
    if not len(data) or not kolonner or not paneler:
        ax = fig.add_subplot(111)
        ax.text(0.5, 0.5, "Ingen data – sjekk at punktene er satt", ha="center", va="center")
        ax.set_axis_off()
        return
    akser = fig.subplots(len(kolonner), len(paneler), squeeze=False, sharey="row")
    for r, k in enumerate(kolonner):
        for c, (pn, a, b) in enumerate(paneler):
            ax = akser[r][c]
            et = etikett(pn, a, b)
            for i, n in enumerate(navn):
                d = data[(data["forsok"] == n) & (data["uttrekk"] == et)]
                if len(d):
                    ax.plot(d["t_etter_punkt_s"] / 60, d[k], lw=1.0, color=FARGER[i % len(FARGER)], label=n)
            ax.set_xlim(a, b)
            ax.grid(alpha=0.3)
            sett_tidsakse(ax, "Tid etter punktet [m:ss]" if r == len(kolonner) - 1 else "")
            if r < len(kolonner) - 1:
                ax.tick_params(labelbottom=False)
            if r == 0:
                ax.set_title(f"{pn}\n{fmt_intervall(a, b)} etter punktet", fontsize=9)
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

    rot = tk.Tk()
    rot.title("REC-synk – video og data matchet med REC-klokka")
    rot.geometry("1500x920")
    rot.minsize(1150, 680)

    oppsett = {}
    for kilde in (OPPSETTFIL, GAMMELT_OPPSETT):
        if os.path.exists(kilde):
            try:
                oppsett = json.load(open(kilde, encoding="utf-8"))
                break
            except Exception:
                oppsett = {}
    lagrede_punkter = oppsett.get("punkter", [])

    S = dict(liste=les_liste(), aktiv=None, video=None, t=0.0, maks=1.0, fps=25.0, spiller=False,
             sist=None, jobb=None, foto=None, fra_glider=False, ax=None, markor=None, bg=None)

    panel = ttk.Frame(rot, padding=8)
    panel.pack(side=tk.LEFT, fill=tk.Y)
    ttk.Label(panel, text="Forsøk", font=("TkDefaultFont", 10, "bold")).pack(anchor="w")
    kol_tre = ["navn"] + [f"p{i}" for i in range(ANTALL_PUNKTER)] + ["video"]
    tre = ttk.Treeview(panel, columns=kol_tre, show="headings", height=7, selectmode="extended")
    tre.heading("navn", text="Navn")
    tre.column("navn", width=150, anchor="w")
    for i in range(ANTALL_PUNKTER):
        tre.heading(f"p{i}", text=f"P{i + 1}")
        tre.column(f"p{i}", width=58, anchor="center")
    tre.heading("video", text="Video")
    tre.column("video", width=42, anchor="center")
    tre.pack(fill=tk.X)
    rad = ttk.Frame(panel)
    rad.pack(fill=tk.X, pady=(2, 0))
    ttk.Button(rad, text="Legg til forsøk …", command=lambda: legg_til()).pack(side=tk.LEFT, expand=True, fill=tk.X)
    ttk.Button(rad, text="Gi navn", command=lambda: gi_navn()).pack(side=tk.LEFT, padx=2)
    ttk.Button(rad, text="Fjern", command=lambda: fjern()).pack(side=tk.LEFT)
    ttk.Label(panel, text="P1–P3 = tid_s for punktet (– = ikke satt). Ctrl-klikk for å velge flere.",
              foreground="gray", wraplength=330).pack(anchor="w")

    ttk.Separator(panel).pack(fill=tk.X, pady=6)
    ttk.Label(panel, text="Punkter (likt for alle forsøk)", font=("TkDefaultFont", 10, "bold")).pack(anchor="w")
    pg = ttk.Frame(panel)
    pg.pack(fill=tk.X)
    ttk.Label(pg, text="Navn").grid(row=0, column=1, sticky="w")
    ttk.Label(pg, text="Intervall etter punktet").grid(row=0, column=2, sticky="w")
    punkt_navn, punkt_iv = [], []
    for i in range(ANTALL_PUNKTER):
        lagret = lagrede_punkter[i] if i < len(lagrede_punkter) else {}
        tk.Label(pg, text=f"P{i + 1}", fg="white", bg=PUNKTFARGER[i], width=3).grid(row=i + 1, column=0, padx=(0, 4), pady=1)
        nv = tk.StringVar(value=lagret.get("navn", f"Punkt {i + 1}"))
        iv = tk.StringVar(value=lagret.get("intervall", "0:00-0:30"))
        ttk.Entry(pg, textvariable=nv, width=16).grid(row=i + 1, column=1, sticky="ew", padx=(0, 4))
        ttk.Entry(pg, textvariable=iv, width=18).grid(row=i + 1, column=2, sticky="ew")
        punkt_navn.append(nv)
        punkt_iv.append(iv)
        for var in (nv, iv):
            var.trace_add("write", lambda *a: rot.after_idle(tegn_graf) if S["aktiv"] else None)
    pg.columnconfigure(1, weight=1)
    pg.columnconfigure(2, weight=1)
    ttk.Label(panel, text="F.eks. 0:00-0:30, eller flere: 0:00-0:30; 1:00-1:30", foreground="gray").pack(anchor="w")

    ttk.Label(panel, text="Kolonner (Ctrl-klikk for flere)").pack(anchor="w", pady=(6, 0))
    kol_ramme = ttk.Frame(panel)
    kol_ramme.pack(fill=tk.X)
    kol_liste = tk.Listbox(kol_ramme, selectmode=tk.EXTENDED, height=7, exportselection=False)
    rull = ttk.Scrollbar(kol_ramme, orient=tk.VERTICAL, command=kol_liste.yview)
    kol_liste.configure(yscrollcommand=rull.set)
    kol_liste.pack(side=tk.LEFT, fill=tk.X, expand=True)
    rull.pack(side=tk.LEFT, fill=tk.Y)
    kol_liste.bind("<<ListboxSelect>>", lambda e: tegn_graf())

    ttk.Button(panel, text="Plot sammenligning", command=lambda: plot_sammenligning()).pack(fill=tk.X, pady=(8, 2))
    ttk.Button(panel, text="Eksporter Excel …", command=lambda: eksporter()).pack(fill=tk.X, pady=2)
    vrad = ttk.Frame(panel)
    vrad.pack(fill=tk.X, pady=2)
    ttk.Button(vrad, text="Videoer side om side, start på", command=lambda: side_om_side()).pack(
        side=tk.LEFT, expand=True, fill=tk.X)
    synk_var = tk.StringVar(value="P1")
    ttk.Combobox(vrad, textvariable=synk_var, width=4, state="readonly",
                 values=[f"P{i + 1}" for i in range(ANTALL_PUNKTER)]).pack(side=tk.LEFT, padx=(4, 0))
    ttk.Button(panel, text="Les REC-klokka i videoene …", command=lambda: les_rec_gui()).pack(fill=tk.X, pady=2)
    info = tk.StringVar()
    ttk.Label(panel, textvariable=info, foreground="gray", wraplength=330, justify=tk.LEFT).pack(anchor="w", pady=6)

    hoyre = ttk.Frame(rot)
    hoyre.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
    kontroll = ttk.Frame(hoyre, padding=(4, 4))
    kontroll.pack(side=tk.BOTTOM, fill=tk.X)
    punktrad = ttk.Frame(hoyre, padding=(4, 2))
    punktrad.pack(side=tk.BOTTOM, fill=tk.X)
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

    for i in range(ANTALL_PUNKTER):
        tk.Button(punktrad, text=f"⚑ Sett P{i + 1} her", fg="white", bg=PUNKTFARGER[i],
                  activebackground=PUNKTFARGER[i], relief=tk.FLAT, padx=8,
                  command=lambda i=i: sett_punkt(i)).pack(side=tk.LEFT, padx=(0 if i == 0 else 6, 1))
        ttk.Button(punktrad, text=f"→ P{i + 1}", width=5, command=lambda i=i: gaa_til(i)).pack(side=tk.LEFT)
    ttk.Button(punktrad, text="Fjern punkt …", command=lambda: fjern_punkt()).pack(side=tk.LEFT, padx=10)
    posisjon = tk.StringVar()
    synkrad = ttk.Frame(hoyre, padding=(4, 2))
    synkrad.pack(side=tk.BOTTOM, fill=tk.X, before=punktrad)
    ttk.Label(synkrad, textvariable=posisjon, font=("TkDefaultFont", 10, "bold")).pack(side=tk.LEFT)
    synkrad2 = ttk.Frame(hoyre, padding=(4, 0))
    synkrad2.pack(side=tk.BOTTOM, fill=tk.X, before=synkrad)
    ttk.Label(synkrad2, text="Synk:  REC − tid_s =").pack(side=tk.LEFT)
    for d in (-1, -0.1):
        ttk.Button(synkrad2, text=f"{d:+g}", width=5, command=lambda d=d: juster_forskyvning(d)).pack(side=tk.LEFT)
    forsk_var = tk.StringVar()
    forsk_felt = ttk.Entry(synkrad2, textvariable=forsk_var, width=8, justify="center")
    forsk_felt.pack(side=tk.LEFT, padx=2)
    forsk_felt.bind("<Return>", lambda e: forsk_fra_felt())
    for d in (0.1, 1):
        ttk.Button(synkrad2, text=f"{d:+g}", width=5, command=lambda d=d: juster_forskyvning(d)).pack(side=tk.LEFT)
    ttk.Label(synkrad2, text="s").pack(side=tk.LEFT, padx=(2, 6))
    ttk.Button(synkrad2, text="Auto", width=6, command=lambda: auto_forskyvning()).pack(side=tk.LEFT)
    synk_tekst = tk.StringVar()
    ttk.Label(synkrad2, textvariable=synk_tekst, foreground="gray").pack(side=tk.LEFT, padx=8)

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
        return punkt_navn[i].get().strip() or f"Punkt {i + 1}"

    def punkter_def(stille=False):
        ut = []
        for i in range(ANTALL_PUNKTER):
            tekst = punkt_iv[i].get().strip()
            if not tekst:
                continue
            try:
                ivs = tolk_intervaller(tekst)
            except ValueError as e:
                if not stille:
                    messagebox.showwarning("Intervall", f"P{i + 1}: {e}", parent=rot)
                    return None
                continue
            if ivs:
                ut.append((i, pnavn(i), ivs))
        return ut

    def vis_liste(velg=None):
        tre.delete(*tre.get_children())
        for i, f in enumerate(S["liste"]):
            tre.insert("", tk.END, iid=str(i), values=(
                f.navn, *[f"{p:.1f}" if satt(p) else "–" for p in f.punkter],
                "✓" if f.videofil and os.path.exists(f.videofil) else "✗"))
        if velg is not None and str(velg) in tre.get_children():
            tre.selection_set(str(velg))
            tre.focus(str(velg))
        mangler = sum(not satt(p) for f in S["liste"] for p in f.punkter)
        uten_kart = [f.navn for f in S["liste"] if f.videofil and os.path.exists(f.videofil)
                     and not os.path.exists(rec_sti(f.videofil))]
        info.set(f"{len(S['liste'])} forsøk" + (f", {mangler} punkter ikke satt" if mangler else
                                                  ", alle punkter satt ✓")
                 + (f"\n⚠ REC-klokka ikke lest: {', '.join(uten_kart)} – trykk «Les REC-klokka»" if uten_kart else
                    "\nREC-klokka lest ✓ for alle videoene"))

    def lagre():
        try:
            lagre_liste(S["liste"])
        except Exception as e:
            messagebox.showerror("Lagre", f"Kunne ikke lagre forsok.csv:\n{e}", parent=rot)

    def legg_til():
        stier = filedialog.askopenfilenames(parent=rot, title="Velg datafiler (ett per forsøk)",
                                            filetypes=[("Loggdata", "*.xlsx *.xlsm *.xls *.csv"), ("Alle", "*.*")])
        for s in stier:
            if any(os.path.normcase(f.datafil) == os.path.normcase(s) for f in S["liste"]):
                continue
            stamme = os.path.splitext(os.path.basename(s))[0]
            navn = stamme.split("_", 1)[1] if stamme.lower().startswith("data_") else stamme
            video = finn_video_for(s)
            if not video and messagebox.askyesno("Video", f"Fant ingen video for {os.path.basename(s)}.\n"
                                                           "Vil du velge videoen selv?", parent=rot):
                video = filedialog.askopenfilename(parent=rot, title=f"Video for {navn}", filetypes=[
                    ("Video", " ".join("*" + e for e in VIDEO_ENDELSER)), ("Alle", "*.*")])
            S["liste"].append(Forsok(navn, s, video or ""))
        if stier:
            lagre()
            vis_liste(len(S["liste"]) - 1)
            velg_aktiv()

    def valgte():
        return [S["liste"][int(i)] for i in tre.selection()]

    def gi_navn():
        f = S["aktiv"]
        if f is None:
            return
        nytt = simpledialog.askstring("Navn", "Nytt navn på forsøket (f.eks. CV2, MV140):",
                                      initialvalue=f.navn, parent=rot)
        if nytt:
            f.navn = nytt.strip()
            lagre()
            vis_liste(S["liste"].index(f))

    def fjern():
        for f in valgte():
            if messagebox.askyesno("Fjern", f"Fjerne «{f.navn}» fra listen?\n(Filene slettes ikke.)", parent=rot):
                S["liste"].remove(f)
                if S["aktiv"] is f:
                    S["aktiv"] = None
        lagre()
        vis_liste()

    # ------------------------------------------------------------
    # Choose print
    # ------------------------------------------------------------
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
        vis_synk()
        glider.configure(to=S["maks"])
        oppdater_kolonner(df)
        forste = next((p for p in f.punkter if satt(p)), None)
        S["t"] = forste if forste is not None else min(S["t"], S["maks"])
        tegn_graf()

    tre.bind("<<TreeviewSelect>>", velg_aktiv)

    def oppdater_kolonner(df):
        valgt = [kol_liste.get(i) for i in kol_liste.curselection()] or oppsett.get("kolonner") or STANDARD_KOLONNER
        alle = [c for c in tallkolonner(df) if c not in ("timestamp_ms", "tid_s")]
        if alle == list(kol_liste.get(0, tk.END)):
            return
        kol_liste.delete(0, tk.END)
        for c in alle:
            kol_liste.insert(tk.END, c)
            if c in valgt:
                kol_liste.selection_set(tk.END)
        if not kol_liste.curselection() and alle:
            kol_liste.selection_set(0)

    def kolonner():
        return [kol_liste.get(i) for i in kol_liste.curselection()]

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
        definisjon = {nr: ivs for nr, _, ivs in (punkter_def(stille=True) or [])}
        for i, p in enumerate(f.punkter):
            if not satt(p):
                continue
            ax.axvline(p / 60, color=PUNKTFARGER[i], ls="--", lw=1.3)
            ax.text(p / 60, 1.0, f" P{i + 1}", color=PUNKTFARGER[i], transform=ax.get_xaxis_transform(),
                    va="top", ha="left", fontsize=9, fontweight="bold")
            for a, b in definisjon.get(i, []):
                ax.axvspan((p + a * 60) / 60, (p + b * 60) / 60, color=PUNKTFARGER[i], alpha=0.15)
        ax.set_xlim(0, S["maks"] / 60)
        sett_tidsakse(ax, "tid_s i logg/video [m:ss]   (skravert = uttrekk)")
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

    def klikk(e):
        if e.inaxes is S["ax"] and e.xdata is not None:
            sett_t(e.xdata * 60)

    lerret.mpl_connect("draw_event", ved_tegning)
    lerret.mpl_connect("button_press_event", klikk)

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
        tekst = f"tid_s = {S['t']:.2f}"
        if S["video"] is not None and f.kart() is not None:
            tekst += f"     REC {fmt_rec(f.rec_for_tid(S['t']))}  (= klokka i videoen)"
        elif S["video"] is not None:
            tekst += "     ⚠ REC-klokka ikke lest – video ikke synkronisert"
        forran = [(S["t"] - p, i) for i, p in enumerate(f.punkter) if satt(p) and p <= S["t"] + 1e-6]
        if forran:
            rel, i = min(forran)
            tekst += f"   →   P{i + 1} ({pnavn(i)}) + {fmt_tid(rel / 60)}"
        posisjon.set(tekst)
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
        brukt = time.perf_counter() - na
        S["jobb"] = rot.after(max(1, int(1000 / min(S["fps"], 30) - brukt * 1000)), tikk)

    def sett_punkt(i):
        f = S["aktiv"]
        if f is None:
            messagebox.showinfo("Punkt", "Velg et forsøk i listen først.", parent=rot)
            return
        f.punkter[i] = round(S["t"], 3)
        lagre()
        vis_liste(S["liste"].index(f))
        tegn_graf()

    def gaa_til(i):
        f = S["aktiv"]
        if f is not None and satt(f.punkter[i]):
            sett_t(f.punkter[i])

    def fjern_punkt():
        f = S["aktiv"]
        if f is None:
            return
        nr = simpledialog.askinteger("Fjern punkt", f"Hvilket punkt skal fjernes i «{f.navn}»? (1–{ANTALL_PUNKTER})",
                                     minvalue=1, maxvalue=ANTALL_PUNKTER, parent=rot)
        if nr:
            f.punkter[nr - 1] = NAN
            lagre()
            vis_liste(S["liste"].index(f))
            tegn_graf()

    def tast(fn):
        if not isinstance(rot.focus_get(), (ttk.Entry, tk.Entry, ttk.Combobox, tk.Listbox, ttk.Treeview)):
            fn()

    rot.bind("<space>", lambda e: tast(spill_pause))
    rot.bind("<Left>", lambda e: tast(lambda: sett_t(S["t"] - 1 / S["fps"])))
    rot.bind("<Right>", lambda e: tast(lambda: sett_t(S["t"] + 1 / S["fps"])))
    rot.bind("<Shift-Left>", lambda e: tast(lambda: sett_t(S["t"] - 1)))
    rot.bind("<Shift-Right>", lambda e: tast(lambda: sett_t(S["t"] + 1)))
    for i in range(ANTALL_PUNKTER):
        rot.bind(str(i + 1), lambda e, i=i: tast(lambda: sett_punkt(i)))

    def lagre_oppsett():
        try:
            json.dump(dict(punkter=[dict(navn=pnavn(i), intervall=punkt_iv[i].get()) for i in range(ANTALL_PUNKTER)],
                           kolonner=kolonner()),
                      open(OPPSETTFIL, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
        except Exception:
            pass

    # ------------------------------------------------------------
    # Comparison and export
    # ------------------------------------------------------------
    def forbered():
        pd_ = punkter_def()
        if pd_ is None:
            return None
        if not pd_:
            messagebox.showinfo("Intervall", "Skriv et intervall for minst ett punkt, f.eks. 0:00-0:30", parent=rot)
            return None
        k = kolonner()
        if not k:
            messagebox.showinfo("Kolonner", "Merk minst én kolonne.", parent=rot)
            return None
        forsok = valgte() if len(tre.selection()) > 1 else S["liste"]
        if not forsok:
            messagebox.showinfo("Forsøk", "Legg til forsøk først.", parent=rot)
            return None
        rot.configure(cursor="watch")
        rot.update_idletasks()
        try:
            data, stat, rep, hoppet = trekk_ut(forsok, pd_, k)
        except Exception as e:
            messagebox.showerror("Uttrekk", str(e), parent=rot)
            return None
        finally:
            rot.configure(cursor="")
        if hoppet:
            messagebox.showwarning("Uttrekk", "Hoppet over (ikke satt):\n" + "\n".join(hoppet), parent=rot)
        lagre_oppsett()
        return forsok, pd_, k, data, stat, rep

    def plot_sammenligning():
        r = forbered()
        if not r:
            return
        forsok, pd_, k, data, stat, rep = r
        navn = [f.navn for f in forsok]
        vindu = tk.Toplevel(rot)
        vindu.title("Sammenligning – tid etter hvert punkt")
        vindu.geometry("1300x820")
        tabell = ttk.Treeview(vindu, columns=("punkt", "intervall", "kolonne", "n", "snitt", "sd", "spenn", "cv"),
                              show="headings", height=min(9, max(3, len(rep))))
        for c, tekst, b in (("punkt", "Punkt", 150), ("intervall", "Intervall", 110), ("kolonne", "Kolonne", 130),
                            ("n", "Forsøk", 60), ("snitt", "Snitt av snitt", 110),
                            ("sd", "SD mellom forsøk", 120), ("spenn", "Spenn (maks−min)", 120), ("cv", "CV %", 70)):
            tabell.heading(c, text=tekst)
            tabell.column(c, width=b, anchor="center")
        for _, x in rep.iterrows():
            tabell.insert("", tk.END, values=(x["punkt"], x["intervall"], x["kolonne"], x["antall_forsok"],
                                              f"{x['snitt_av_snitt']:.2f}", f"{x['sd_mellom_forsok']:.2f}",
                                              f"{x['spenn']:.2f}", f"{x['cv_pst']:.1f}"))
        tabell.pack(side=tk.BOTTOM, fill=tk.X)
        ttk.Label(vindu, text="Repeterbarhet: snitt per forsøk sammenlignet mellom forsøkene",
                  padding=(6, 2)).pack(side=tk.BOTTOM, anchor="w")
        f2 = Figure(figsize=(11, 6), dpi=100, layout="constrained")
        tegn_sammenligning(f2, data, pd_, k, navn)
        c2 = FigureCanvasTkAgg(f2, master=vindu)
        NavigationToolbar2Tk(c2, vindu).update()
        c2.get_tk_widget().pack(fill=tk.BOTH, expand=True)
        c2.draw()

    def eksporter():
        r = forbered()
        if not r:
            return
        forsok, pd_, k, data, stat, rep = r
        sti = filedialog.asksaveasfilename(parent=rot, defaultextension=".xlsx",
                                           initialfile=f"uttrekk_{dt.datetime.now():%Y%m%d_%H%M}.xlsx",
                                           initialdir=HER, filetypes=[("Excel", "*.xlsx")])
        if not sti:
            return
        try:
            eksporter_excel(sti, forsok, pd_, [f"{n}: {punkt_iv[nr].get()}" for nr, n, _ in pd_],
                            k, data, stat, rep)
        except Exception as e:
            messagebox.showerror("Eksport", f"Kunne ikke lagre:\n{e}", parent=rot)
            return
        messagebox.showinfo("Eksport", f"Lagret:\n{sti}\n\nArk: Oppsett, Repeterbarhet, Statistikk og ett ark "
                                       f"per punkt/intervall.", parent=rot)

    def side_om_side():
        forsok = [f for f in (valgte() if len(tre.selection()) > 1 else S["liste"])
                  if f.videofil and os.path.exists(f.videofil)]
        if len(forsok) < 2:
            messagebox.showinfo("Videoer", "Trenger minst to forsøk med video.", parent=rot)
            return
        if len(forsok) > 4:
            messagebox.showinfo("Videoer", "Viser de fire første forsøkene.", parent=rot)
            forsok = forsok[:4]
        stopp()
        try:
            videoer = [Video(f.videofil) for f in forsok]
        except Exception as e:
            messagebox.showerror("Video", str(e), parent=rot)
            return
        kol = (kolonner() or [None])[0]
        V = dict(fps=min(f.snitt_fps(v) for f, v in zip(forsok, videoer)), nr=int(synk_var.get()[1:]) - 1, rel=0.0, spiller=False, sist=None, jobb=None, foto=[None] * len(forsok),
                 fra_glider=False, bg=None, linjer=[], markor=None, x0=-5.0, bredde=60.0)

        vindu = tk.Toplevel(rot)
        vindu.geometry("1500x900")
        vindu.minsize(1000, 650)

        topp = ttk.Frame(vindu, padding=(6, 6))
        topp.pack(side=tk.TOP, fill=tk.X)
        ttk.Label(topp, text="Synk på:", font=("TkDefaultFont", 10, "bold")).pack(side=tk.LEFT)
        pknapper = []
        for i in range(ANTALL_PUNKTER):
            b = tk.Button(topp, text=f"P{i + 1}  {pnavn(i)}", fg="white", bg=PUNKTFARGER[i],
                          activebackground=PUNKTFARGER[i], relief=tk.FLAT, padx=10,
                          command=lambda i=i: bytt_punkt(i))
            b.pack(side=tk.LEFT, padx=4)
            pknapper.append(b)
        ttk.Label(topp, text="   (tast 1/2/3)   Graf:").pack(side=tk.LEFT)
        graf_kol = tk.StringVar(value=kol or "")
        ttk.Combobox(topp, textvariable=graf_kol, width=16, state="readonly",
                     values=list(kol_liste.get(0, tk.END))).pack(side=tk.LEFT, padx=4)
        graf_kol.trace_add("write", lambda *a: tegn_vgraf())

        kontroll2 = ttk.Frame(vindu, padding=(6, 4))
        kontroll2.pack(side=tk.BOTTOM, fill=tk.X)
        deler2 = tk.PanedWindow(vindu, orient=tk.VERTICAL, sashwidth=6, sashrelief=tk.RAISED)
        deler2.pack(side=tk.TOP, fill=tk.BOTH, expand=True)
        rutenett = ttk.Frame(deler2)
        graf2 = ttk.Frame(deler2)
        deler2.add(rutenett, stretch="always", minsize=200)
        deler2.add(graf2, stretch="always", minsize=120)
        vindu.after(300, lambda: deler2.sash_place(0, 0, int(deler2.winfo_height() * 0.68)))

        bilder, statuser = [], []
        for i, f in enumerate(forsok):
            r = ttk.Frame(rutenett, padding=3)
            r.grid(row=0, column=i, sticky="nsew")
            rutenett.columnconfigure(i, weight=1, uniform="v")
            ttk.Label(r, text=f.navn, font=("TkDefaultFont", 11, "bold"), foreground=FARGER[i]).pack(anchor="w")
            lb = tk.Label(r, bg="black", fg="gray")
            lb.pack(fill=tk.BOTH, expand=True)
            st = tk.StringVar()
            ttk.Label(r, textvariable=st).pack(anchor="w")
            bilder.append(lb)
            statuser.append(st)
        rutenett.rowconfigure(0, weight=1)

        fig2 = Figure(figsize=(9, 2.6), dpi=100, layout="constrained")
        c2 = FigureCanvasTkAgg(fig2, master=graf2)
        c2.get_tk_widget().pack(fill=tk.BOTH, expand=True)

        def k2(tekst, cmd, bredde=5):
            ttk.Button(kontroll2, text=tekst, width=bredde, command=cmd).pack(side=tk.LEFT, padx=1)

        k2("⏮ P", lambda: sett_rel(0.0))
        k2("−10 s", lambda: sett_rel(V["rel"] - 10), 6)
        k2("−1 s", lambda: sett_rel(V["rel"] - 1))
        k2("◀|", lambda: sett_rel(V["rel"] - 1 / V["fps"]), 4)
        spill2 = ttk.Button(kontroll2, text="▶", width=4, command=lambda: spill_pause2())
        spill2.pack(side=tk.LEFT, padx=1)
        k2("|▶", lambda: sett_rel(V["rel"] + 1 / V["fps"]), 4)
        k2("+1 s", lambda: sett_rel(V["rel"] + 1))
        k2("+10 s", lambda: sett_rel(V["rel"] + 10), 6)
        hast2 = tk.StringVar(value="1x")
        ttk.Combobox(kontroll2, textvariable=hast2, width=6, state="readonly",
                     values=["0.25x", "0.5x", "1x", "2x", "4x", "8x"]).pack(side=tk.LEFT, padx=6)
        glider2 = ttk.Scale(kontroll2, from_=-10, to=60, orient=tk.HORIZONTAL,
                            command=lambda v: (None if V["fra_glider"] else sett_rel(float(v))))
        glider2.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=6)
        tid2 = tk.StringVar()
        ttk.Label(kontroll2, textvariable=tid2, width=24, font=("TkDefaultFont", 10, "bold")).pack(side=tk.LEFT)

        def p(i):
            return forsok[i].punkter[V["nr"]]

        def rel_grenser():
            lav = max(-p(i) for i in range(len(forsok)))
            hoy = min(f.video_tidsrom(v)[1] - p(i) for i, (f, v) in enumerate(zip(forsok, videoer)))
            return max(lav, -30.0), hoy

        def bytt_punkt(i):
            uten = [f.navn for f in forsok if not satt(f.punkter[i])]
            if uten:
                messagebox.showinfo("Punkt", f"P{i + 1} er ikke satt i: {', '.join(uten)}", parent=vindu)
                return
            V["nr"] = i
            synk_var.set(f"P{i + 1}")
            for j, b in enumerate(pknapper):
                b.configure(relief=tk.SUNKEN if j == i else tk.FLAT, font=("TkDefaultFont", 10, "bold" if j == i else "normal"))
            vindu.title(f"Side om side – t = 0 ved P{i + 1} ({pnavn(i)})")
            lav, hoy = rel_grenser()
            glider2.configure(from_=lav, to=hoy)
            ivs = {nr: v for nr, _, v in (punkter_def(stille=True) or [])}.get(i, [])
            V["bredde"] = max(30.0, max((b * 60 for _, b in ivs), default=0) + 10)
            V["x0"] = -5.0
            V["rel"] = 0.0
            tegn_vgraf()

        def tegn_vgraf():
            fig2.clear()
            V["bg"] = None
            ax = fig2.add_subplot(111)
            k = graf_kol.get()
            V["ax"] = ax
            V["serier"] = []
            for i, f in enumerate(forsok):
                df, t = f.data()
                y = pd.to_numeric(df[k], errors="coerce").to_numpy(float) if k in df.columns else np.full(len(t), np.nan)
                V["serier"].append((t - p(i), y))
                ax.plot(t - p(i), y, lw=1.0, color=FARGER[i], label=f.navn)
            for nr, _, ivs in (punkter_def(stille=True) or []):
                if nr == V["nr"]:
                    for a, b in ivs:
                        ax.axvspan(a * 60, b * 60, color=PUNKTFARGER[nr], alpha=0.12)
            ax.axvline(0, color=PUNKTFARGER[V["nr"]], ls="--", lw=1.2)
            ax.set_xlabel(f"sekunder etter P{V['nr'] + 1} ({pnavn(V['nr'])})   (skravert = uttrekk)")
            ax.set_ylabel(k)
            ax.grid(alpha=0.3)
            ax.legend(fontsize=8, loc="upper right")
            sett_vindu()
            V["markor"] = ax.axvline(V["rel"], color="k", lw=1.2, animated=True)
            c2.draw()
            oppdater2()

        def sett_vindu():
            ax = V["ax"]
            x0, x1 = V["x0"], V["x0"] + V["bredde"]
            ax.set_xlim(x0, x1)
            synlig = [y[(r >= x0) & (r <= x1)] for r, y in V["serier"]]
            synlig = np.concatenate([s[~np.isnan(s)] for s in synlig]) if synlig else np.array([])
            if len(synlig):
                lo, hi = synlig.min(), synlig.max()
                marg = 0.05 * (hi - lo or 1)
                ax.set_ylim(lo - marg, hi + marg)

        def ved_tegning2(_e):
            if V.get("ax") is not None:
                V["bg"] = c2.copy_from_bbox(V["ax"].bbox)
                tegn_markor2()

        def tegn_markor2():
            if V["bg"] is None or V["markor"] is None:
                return
            c2.restore_region(V["bg"])
            V["ax"].draw_artist(V["markor"])
            c2.blit(V["ax"].bbox)

        def klikk2(e):
            if e.inaxes is V.get("ax") and e.xdata is not None:
                sett_rel(e.xdata)

        c2.mpl_connect("draw_event", ved_tegning2)
        c2.mpl_connect("button_press_event", klikk2)

        def vis(i, bgr):
            lb = bilder[i]
            bw, bh = max(lb.winfo_width(), 40), max(lb.winfo_height(), 40)
            if bgr is None:
                lb.configure(image="", text="utenfor video")
                V["foto"][i] = None
                return
            h, w = bgr.shape[:2]
            s = min(bw / w, bh / h)
            if abs(s - 1) > 0.01:
                bgr = cv2.resize(bgr, (max(1, int(w * s)), max(1, int(h * s))), interpolation=cv2.INTER_AREA)
            V["foto"][i] = ImageTk.PhotoImage(Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)))
            lb.configure(image=V["foto"][i], text="")

        def oppdater2():
            lav, hoy = rel_grenser()
            V["rel"] = min(max(V["rel"], lav), hoy)
            k = graf_kol.get()
            for i, (f, v) in enumerate(zip(forsok, videoer)):
                tid = p(i) + V["rel"]
                vis(i, v.bilde(f.bilde_for_tid(tid, v)))
                r, y = V["serier"][i] if V.get("serier") else (None, None)
                verdi = ""
                if r is not None:
                    m = ~np.isnan(y)
                    if m.any() and r[m][0] <= V["rel"] <= r[m][-1]:
                        verdi = f"   {k} = {np.interp(V['rel'], r[m], y[m]):.1f}".replace(".", ",")
                statuser[i].set(f"tid_s = {tid:.2f}   REC {fmt_rec(f.rec_for_tid(tid))}{verdi}")
            if V.get("ax") is not None and not (V["x0"] <= V["rel"] <= V["x0"] + V["bredde"]):
                V["x0"] = V["rel"] - 0.1 * V["bredde"]
                sett_vindu()
                c2.draw()
            if V["markor"] is not None:
                V["markor"].set_xdata([V["rel"]] * 2)
                tegn_markor2()
            V["fra_glider"] = True
            glider2.set(V["rel"])
            V["fra_glider"] = False
            fortegn = "+" if V["rel"] >= 0 else "−"
            tid2.set(f"P{V['nr'] + 1} {fortegn} {fmt_tid(abs(V['rel']) / 60)}")

        def sett_rel(r):
            V["rel"] = r
            oppdater2()

        def spill_pause2():
            if V["spiller"]:
                stopp2()
            else:
                V["spiller"] = True
                V["sist"] = time.perf_counter()
                spill2.configure(text="⏸")
                tikk2()

        def stopp2():
            V["spiller"] = False
            spill2.configure(text="▶")
            if V["jobb"]:
                vindu.after_cancel(V["jobb"])
                V["jobb"] = None

        def tikk2():
            if not V["spiller"]:
                return
            na = time.perf_counter()
            try:
                hast = float(hast2.get().rstrip("x"))
            except ValueError:
                hast = 1.0
            V["rel"] += (na - V["sist"]) * hast
            V["sist"] = na
            if V["rel"] >= rel_grenser()[1]:
                oppdater2()
                stopp2()
                return
            oppdater2()
            brukt = time.perf_counter() - na
            V["jobb"] = vindu.after(max(1, int(1000 / min(V["fps"], 30) - brukt * 1000)), tikk2)

        def tast2(fn):
            if not isinstance(vindu.focus_get(), (ttk.Entry, tk.Entry, ttk.Combobox)):
                fn()

        vindu.bind("<space>", lambda e: tast2(spill_pause2))
        vindu.bind("<Left>", lambda e: tast2(lambda: sett_rel(V["rel"] - 1 / V["fps"])))
        vindu.bind("<Right>", lambda e: tast2(lambda: sett_rel(V["rel"] + 1 / V["fps"])))
        vindu.bind("<Shift-Left>", lambda e: tast2(lambda: sett_rel(V["rel"] - 1)))
        vindu.bind("<Shift-Right>", lambda e: tast2(lambda: sett_rel(V["rel"] + 1)))
        for i in range(ANTALL_PUNKTER):
            vindu.bind(str(i + 1), lambda e, i=i: tast2(lambda: bytt_punkt(i)))

        def lukk2():
            stopp2()
            for v in videoer:
                v.lukk()
            vindu.destroy()

        vindu.protocol("WM_DELETE_WINDOW", lukk2)
        start_nr = V["nr"] if all(satt(f.punkter[V["nr"]]) for f in forsok) else \
            next((i for i in range(ANTALL_PUNKTER) if all(satt(f.punkter[i]) for f in forsok)), None)
        if start_nr is None:
            vindu.destroy()
            for v in videoer:
                v.lukk()
            messagebox.showinfo("Videoer", "Ingen punkter er satt i alle forsøkene ennå.", parent=rot)
            return
        vindu.after(200, lambda: bytt_punkt(start_nr))

    # ------------------------------------------------------------
    # Synchronisation
    # ------------------------------------------------------------
    def les_rec_gui():
        kandidater = [f for f in (valgte() if len(tre.selection()) > 1 else S["liste"])
                      if f.videofil and os.path.exists(f.videofil)]
        ny = [f for f in kandidater if not os.path.exists(rec_sti(f.videofil))]
        if not ny:
            if not kandidater or not messagebox.askyesno(
                    "REC-klokke", "REC-klokka er allerede lest for alle. Lese på nytt for de valgte forsøkene?",
                    parent=rot):
                return
            ny = kandidater
        stopp()
        import threading
        import queue
        ko, avbryt = queue.Queue(), threading.Event()

        def jobb():
            rapporter = []
            for j, f in enumerate(ny):
                try:
                    df, t = f.data()
                    r = lag_rec_synk(f.videofil, df, t, avbryt=avbryt, fremdrift=lambda a, tx, j=j, f=f: ko.put(
                        ("fremdrift", (j + a) / len(ny), f"{f.navn}: {tx}")))
                    if r is None:
                        break
                    rapporter.append((f, r))
                except Exception as e:
                    rapporter.append((f, str(e)))
            ko.put(("ferdig", rapporter))

        dlg = tk.Toplevel(rot)
        dlg.title("Leser REC-klokka …")
        dlg.transient(rot)
        pb = ttk.Progressbar(dlg, length=480, mode="determinate", maximum=1.0)
        pb.pack(padx=12, pady=(12, 4))
        txt = tk.StringVar(value="Starter … (leser hvert bilde, et par minutter per video)")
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
                            continue
                        f.forskyvning = r["forslag"]
                        linjer.append(f"{f.navn}: REC − tid_s = {r['forslag']:.2f} s  "
                                      f"(radteller {r['fra_rader']:.2f}, filnavn {r['fra_filnavn']:.2f}); "
                                      f"bildetakt {r['fps_min']:.1f}–{r['fps_maks']:.1f} b/s")
                    lagre()
                    aktiv = S["aktiv"]
                    S["aktiv"] = None
                    vis_liste(S["liste"].index(aktiv) if aktiv in S["liste"] else None)
                    if aktiv is not None:
                        velg_aktiv()
                    messagebox.showinfo("REC-klokke", "\n".join(linjer) or "Avbrutt.", parent=rot)
                    return
            except queue.Empty:
                pass
            rot.after(150, les)

        rot.after(150, les)

    def vis_synk():
        f = S["aktiv"]
        if f is None:
            synk_tekst.set("")
            return
        s = f.synk()
        if s is None:
            forsk_var.set("")
            synk_tekst.set("⚠ REC-klokka er ikke lest for dette forsøket – trykk «Les REC-klokka i videoene»")
            return
        info = s[2]
        forsk_var.set(f"{f.forskyvning:.2f}" if satt(f.forskyvning) else "")
        synk_tekst.set(f"auto: {info.get('forskyvning_rader', NAN):.2f} s fra radteller, "
                       f"{info.get('forskyvning_filnavn', NAN):.2f} s fra filnavn")

    def sett_forskyvning(verdi):
        f = S["aktiv"]
        if f is None or f.synk() is None:
            return
        f.forskyvning = round(verdi, 3)
        lagre()
        vis_synk()
        S["maks"] = max(f.data()[1][-1], f.video_tidsrom(S["video"])[1] if S["video"] else 0.0)
        glider.configure(to=S["maks"])
        oppdater()

    def juster_forskyvning(d):
        f = S["aktiv"]
        if f is not None and satt(f.forskyvning):
            sett_forskyvning(f.forskyvning + d)

    def auto_forskyvning():
        f = S["aktiv"]
        if f is None or f.synk() is None:
            return
        info = f.synk()[2]
        v = next((info[k] for k in ("forskyvning_rader", "forskyvning_filnavn") if satt(info.get(k, NAN))), NAN)
        if satt(v):
            sett_forskyvning(v)

    def forsk_fra_felt(_e=None):
        v = _tall(forsk_var.get())
        if satt(v):
            sett_forskyvning(v)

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
