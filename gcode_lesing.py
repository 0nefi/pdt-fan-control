# ------------------------------------------------------------
# Reads a G-code file and estimates the start time of each layer
# Movement times use a trapezoidal speed profile as in Klipper.
# ------------------------------------------------------------


import io
import math
import re
import sys
import zipfile

import numpy as np

STANDARD_AKSEL = 5000.0
STANDARD_SCV = 5.0
_TALL = re.compile(r"([A-Za-z])\s*(-?\d*\.?\d+(?:[eE][-+]?\d+)?)")


def _ord(linje):
    return {k.upper(): float(v) for k, v in _TALL.findall(linje)}


# ------------------------------------------------------------
# G-code reading
# ------------------------------------------------------------
# Moves, layer changes and print settings from the G-code
def les_gcode(sti, fremdrift=None):
    if zipfile.is_zipfile(sti):
        with zipfile.ZipFile(sti) as z:
            navn = [n for n in z.namelist() if n.lower().endswith(".gcode")]
            if not navn:
                raise ValueError("Fant ingen .gcode inne i 3mf-fila – eksporter G-kode fra sliceren.")
            linjer = io.TextIOWrapper(z.open(sorted(navn)[0]), encoding="utf-8", errors="replace").readlines()
    else:
        with open(sti, encoding="utf-8", errors="replace") as f:
            linjer = f.readlines()

    pos = [0.0, 0.0, 0.0]
    e_abs = 0.0
    abs_xyz, abs_e = True, True
    e_modus_abs = True
    fart = 50.0
    aksel, scv = STANDARD_AKSEL, STANDARD_SCV
    L, U, V, A, S, LAG, EKS, VENT = [], [], [], [], [], [], [], []
    lag = []
    venter_lag = False
    tekst_start = "".join(linjer[: min(len(linjer), 400000)]).upper()
    har_lagkommentar = (";LAYER_CHANGE" in tekst_start) or (";LAYER:" in tekst_start)
    siste_ekstrudering_z = None

    def nytt_lag(z, hoyde, i):
        nr = len(lag) + 1
        lag.append([nr, z, hoyde, i, len(L)])

    n = len(linjer)
    for i, raa in enumerate(linjer):
        if fremdrift and i % 200000 == 0:
            fremdrift(0.6 * i / max(n, 1), f"Leser G-kode: linje {i} av {n}")
        s = raa.strip()
        if not s:
            continue
        if s.startswith(";"):
            k = s[1:].strip()
            ku = k.upper()
            if ku.startswith("LAYER_CHANGE") or ku == "CHANGE_LAYER":
                venter_lag = True
                nytt_lag(pos[2], float("nan"), i)
            elif ku.startswith("LAYER:") and not ku.startswith("LAYER_COUNT"):
                nytt_lag(pos[2], float("nan"), i)
                venter_lag = True
            elif ku.startswith("Z:") and lag and venter_lag:
                try:
                    lag[-1][1] = float(k[2:])
                except ValueError:
                    pass
            elif ku.startswith("HEIGHT:") and lag:
                try:
                    lag[-1][2] = float(k[7:])
                except ValueError:
                    pass
            continue
        kode = s.split(";", 1)[0].strip()
        if not kode:
            continue
        ku = kode.upper()
        if ku.startswith("SET_VELOCITY_LIMIT"):
            m = re.search(r"ACCEL=(\d*\.?\d+)", ku)
            if m:
                aksel = float(m.group(1))
            m = re.search(r"SQUARE_CORNER_VELOCITY=(\d*\.?\d+)", ku)
            if m:
                scv = float(m.group(1))
            continue
        bokstav = ku.split()[0] if ku.split() else ""
        if bokstav in ("G0", "G1", "G00", "G01", "G2", "G3", "G02", "G03"):
            o = _ord(kode[len(bokstav):])
            if "F" in o and o["F"] > 0:
                fart = o["F"] / 60.0
            ny = list(pos)
            for j, akse in enumerate("XYZ"):
                if akse in o:
                    ny[j] = o[akse] if abs_xyz else pos[j] + o[akse]
            de = 0.0
            if "E" in o:
                de = (o["E"] - e_abs) if abs_e else o["E"]
                if abs_e:
                    e_abs = o["E"]
            d = [ny[j] - pos[j] for j in range(3)]
            lengde = math.sqrt(d[0] ** 2 + d[1] ** 2 + d[2] ** 2)
            if bokstav in ("G2", "G3", "G02", "G03") and lengde > 0:
                r = None
                if "R" in o:
                    r = abs(o["R"])
                elif "I" in o or "J" in o:
                    r = math.hypot(o.get("I", 0.0), o.get("J", 0.0))
                if r and r > 1e-6:
                    korde = math.hypot(d[0], d[1])
                    vinkel = 2 * math.asin(min(1.0, korde / (2 * r)))
                    if korde < 1e-9:
                        vinkel = 2 * math.pi
                    lengde = math.hypot(r * vinkel, d[2])
            if lengde > 1e-9:
                if not har_lagkommentar and de > 0 and ny[2] != siste_ekstrudering_z:
                    if siste_ekstrudering_z is None or ny[2] > siste_ekstrudering_z + 1e-6:
                        nytt_lag(ny[2], ny[2] - (siste_ekstrudering_z or 0.0), i)
                    siste_ekstrudering_z = ny[2]
                L.append(lengde)
                U.append((d[0] / lengde, d[1] / lengde, d[2] / lengde))
                V.append(fart)
                A.append(aksel)
                S.append(scv)
                LAG.append(len(lag))
                EKS.append(max(de, 0.0))
                VENT.append(0.0)
            elif de != 0.0:
                L.append(0.0)
                U.append((0.0, 0.0, 0.0))
                V.append(fart)
                A.append(aksel)
                S.append(scv)
                LAG.append(len(lag))
                EKS.append(max(de, 0.0))
                VENT.append(abs(de) / max(fart, 1e-6))
            pos = ny
            if venter_lag and lag and math.isnan(lag[-1][1]) and "Z" in o:
                lag[-1][1] = ny[2]
            continue
        if bokstav in ("G4", "G04"):
            o = _ord(kode[len(bokstav):])
            sek = o.get("S", 0.0) + o.get("P", 0.0) / 1000.0
            if sek > 0:
                L.append(0.0)
                U.append((0.0, 0.0, 0.0))
                V.append(fart)
                A.append(aksel)
                S.append(scv)
                LAG.append(len(lag))
                EKS.append(0.0)
                VENT.append(sek)
            continue
        if bokstav == "G90":
            abs_xyz = True
            abs_e = e_modus_abs
        elif bokstav == "G91":
            abs_xyz = False
            abs_e = False
        elif bokstav == "M82":
            abs_e = e_modus_abs = True
        elif bokstav == "M83":
            abs_e = e_modus_abs = False
        elif bokstav == "G92":
            o = _ord(kode[3:])
            if "E" in o:
                e_abs = o["E"]
            for j, akse in enumerate("XYZ"):
                if akse in o:
                    pos[j] = o[akse]
        elif bokstav == "M204":
            o = _ord(kode[4:])
            for k in ("S", "P"):
                if k in o and o[k] > 0:
                    aksel = o[k]
                    break
        elif bokstav == "M220":
            pass

    tider = planlegg(np.array(L), np.array(U).reshape(-1, 3) if U else np.zeros((0, 3)),
                     np.array(V), np.array(A), np.array(S), np.array(VENT), fremdrift)
    kum = np.concatenate([[0.0], np.cumsum(tider)])
    LAG = np.array(LAG, dtype=int)
    EKS = np.array(EKS)
    ut = []
    eks_idx = np.nonzero(EKS > 0)[0]
    for j, (nr, z, h, linje, b0) in enumerate(lag):
        if j + 1 < len(lag):
            b1 = lag[j + 1][4]
        else:
            b1 = int(eks_idx[-1]) + 1 if len(eks_idx) and eks_idx[-1] >= b0 else len(L)
        if math.isnan(h):
            forrige_z = lag[j - 1][1] if j > 0 else 0.0
            h = z - forrige_z if j > 0 else z
        ut.append(dict(nr=nr, z=round(z, 4), hoyde=round(h, 4), t_start=float(kum[b0]), t_slutt=float(kum[b1]),
                       ekstrudering_mm=float(EKS[b0:b1].sum()), linje=linje + 1))
    ut = [x for x in ut if x["ekstrudering_mm"] > 0]
    for j, x in enumerate(ut, start=1):
        x["nr"] = j
    if fremdrift:
        fremdrift(1.0, "Ferdig")
    return dict(lag=ut, total_tid=float(kum[-1]), bevegelser=len(L),
                info=f"{len(ut)} lag, beregnet {kum[-1] / 60:.1f} min ren bevegelse")


# ------------------------------------------------------------
# Time estimate
# ------------------------------------------------------------
# Time per move with acceleration and cornering speed
def planlegg(L, U, V, A, S, VENT, fremdrift=None):
    n = len(L)
    if n == 0:
        return np.zeros(0)
    bevegelse = L > 0
    junc2 = np.zeros(n)
    forrige = -1
    for i in range(n):
        if not bevegelse[i]:
            forrige = -1
            continue
        if forrige >= 0:
            cos_t = -float(U[forrige] @ U[i])
            if cos_t > 0.999999:
                j2 = 0.0
            elif cos_t < -0.999999:
                j2 = 1e18
            else:
                jd = S[i] ** 2 * (math.sqrt(2.0) - 1.0) / A[i]
                sin_half = math.sqrt(0.5 * (1.0 - cos_t))
                j2 = A[i] * jd * sin_half / (1.0 - sin_half)
            junc2[i] = min(j2, V[i] ** 2, V[forrige] ** 2)
        forrige = i
    if fremdrift:
        fremdrift(0.75, "Planlegger fart …")
    inn2 = np.zeros(n)
    ut2 = np.zeros(n)
    neste_inn = 0.0
    for i in range(n - 1, -1, -1):
        if not bevegelse[i]:
            neste_inn = 0.0
            continue
        ut2[i] = neste_inn
        inn2[i] = min(junc2[i], neste_inn + 2 * A[i] * L[i])
        neste_inn = inn2[i]
    forrige_ut = 0.0
    for i in range(n):
        if not bevegelse[i]:
            forrige_ut = 0.0
            continue
        inn2[i] = min(inn2[i], forrige_ut)
        ut2[i] = min(ut2[i], inn2[i] + 2 * A[i] * L[i])
        forrige_ut = ut2[i]
    if fremdrift:
        fremdrift(0.9, "Beregner tid …")
    v0, v1 = np.sqrt(inn2), np.sqrt(ut2)
    vmax = V.astype(float)
    a = A.astype(float)
    with np.errstate(divide="ignore", invalid="ignore"):
        da = np.maximum(vmax ** 2 - v0 ** 2, 0) / (2 * a)
        dd = np.maximum(vmax ** 2 - v1 ** 2, 0) / (2 * a)
        full = da + dd <= L
        t_full = (vmax - v0) / a + (vmax - v1) / a + (L - da - dd) / vmax
        vp = np.sqrt(np.maximum((2 * a * L + v0 ** 2 + v1 ** 2) / 2, 0))
        t_topp = (vp - v0) / a + (vp - v1) / a
    t = np.where(full, t_full, t_topp)
    t = np.where(bevegelse, np.nan_to_num(t), 0.0) + VENT
    return t


# Seconds -> h:mm:ss
def fmt(s):
    m, sek = divmod(max(s, 0), 60)
    return f"{int(m)}:{sek:05.2f}"


if __name__ == "__main__":
    g = les_gcode(sys.argv[1])
    print(g["info"])
    for x in g["lag"][:5] + [{"nr": "…"}] + g["lag"][-3:]:
        if x["nr"] == "…":
            print("   …")
            continue
        print(f"   lag {x['nr']:4d}  Z {x['z']:7.3f}  h {x['hoyde']:.3f}  start {fmt(x['t_start'])}  "
              f"varighet {x['t_slutt'] - x['t_start']:6.2f} s  (linje {x['linje']})")
