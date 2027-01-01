# -*- coding: utf-8 -*-
"""
LC79 Hũ + MD5 API + Giao diện Neo Brutalism
Thuật toán hợp nhất: JOYBOY36 + FAST-DECAY 12 (1 engine duy nhất)
Tính năng: PIP nổi ngoài app (Document Picture-in-Picture API + fallback)
"""

import json
import logging
import os
import re
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import requests
from flask import Flask, Response, render_template_string, request

# ═══════════════════════════════════════════════════════
# CẤU HÌNH
# ═══════════════════════════════════════════════════════
DEFAULT_AT = os.environ.get("LC79_AT", "897ccdd1391cdbb50091fe7cd3283dd7")

HU_UPSTREAM = os.environ.get(
    "LC79_HU_UPSTREAM",
    os.environ.get(
        "LC79_THUONG_UPSTREAM",
        f"https://wtx.tele68.com/v1/tx/lite-sessions?cp=R&cl=R&pf=web&at={DEFAULT_AT}",
    ),
)
MD5_UPSTREAM = os.environ.get(
    "LC79_MD5_UPSTREAM",
    f"https://wtxmd52.tele68.com/v1/txmd5/sessions?cp=R&cl=R&pf=web&at={DEFAULT_AT}",
)

CREDIT = os.environ.get("API_CREDIT", "chủ nguồn api @Joyboy36vn")
TARGET_SESSIONS = max(20, min(int(os.environ.get("TX_TARGET_SESSIONS", "400")), 2000))
CACHE_TTL = float(os.environ.get("TX_CACHE_TTL", "4"))
HTTP_TIMEOUT = float(os.environ.get("TX_HTTP_TIMEOUT", "20"))
HTTP_RETRIES = int(os.environ.get("TX_HTTP_RETRIES", "2"))
REVERSE_MODE = os.environ.get("REVERSE_MODE", "0").strip() in ("1", "true", "True")

MIN_HIST_STATS = 10

FDA = {
    "half_life": 8,
    "lambda": 0.5 ** (1.0 / 8),
    "min_hist": 10,
    "threshold": 0.0,
    "prec_weight": 0.5,
}

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger("lc79-app")

app = Flask(__name__)
app.config["JSON_AS_ASCII"] = False


@app.after_request
def add_headers(resp: Response) -> Response:
    resp.headers["Access-Control-Allow-Origin"] = "*"
    resp.headers["Access-Control-Allow-Methods"] = "GET, POST, OPTIONS"
    resp.headers["Access-Control-Allow-Headers"] = "Content-Type, Authorization"
    resp.headers["X-Content-Type-Options"] = "nosniff"
    resp.headers["Cache-Control"] = "no-transform, no-cache"
    return resp


@app.route("/favicon.ico", methods=["GET"])
def favicon():
    return ("", 204)


def _json_resp(data: Any, status: int = 200) -> Response:
    return Response(
        json.dumps(data, ensure_ascii=False, indent=2),
        status=status,
        mimetype="application/json; charset=utf-8",
    )


# ═══════════════════════════════════════════════════════
# HELPERS
# ═══════════════════════════════════════════════════════
def _to_bits(hist: List[str]) -> List[int]:
    return [1 if c == "T" else 0 for c in hist]


# ═══════════════════════════════════════════════════════
# FAST-DECAY 12 (nội bộ trong engine hợp nhất)
# ═══════════════════════════════════════════════════════
def _ema_fast_decay(bits: List[int], half_life: float) -> List[float]:
    lam = 0.5 ** (1.0 / half_life)
    out: List[float] = []
    e = float(bits[0])
    for x in bits:
        e = lam * e + (1.0 - lam) * x
        out.append(e)
    return out


def algo_1_markov(hist):
    if len(hist) < 5: return 0
    cur = 1 if hist[-1] == "T" else 0
    trans = {0: [0, 0], 1: [0, 0]}
    for i in range(1, len(hist)):
        p = 1 if hist[i-1] == "T" else 0
        c = 1 if hist[i] == "T" else 0
        trans[p][c] += 1
    t = trans[cur]
    if sum(t) == 0: return 0
    return 1 if t[1] > t[0] else -1


def algo_2_ema(hist):
    if len(hist) < 10: return 0
    bits = _to_bits(hist)
    fast = _ema_fast_decay(bits, 5)[-1]
    slow = _ema_fast_decay(bits, 15)[-1]
    return 1 if fast > slow else -1


def algo_3_rsi(hist, period=14):
    if len(hist) < period + 1: return 0
    bits = _to_bits(hist)
    d = np.diff(np.array(bits[-(period+1):], dtype=float))
    gain = float(np.mean(np.clip(d, 0, None)))
    loss = float(-np.mean(np.clip(d, None, 0)))
    if loss == 0: return 1 if gain > 0 else 0
    rsi = 100.0 - 100.0 / (1.0 + gain / loss)
    return 1 if rsi > 55 else (-1 if rsi < 45 else 0)


def algo_4_streak(hist):
    if len(hist) < 3: return 0
    last = hist[-1]; n = 0
    for v in reversed(hist):
        if v == last: n += 1
        else: break
    if n >= 3: return -1 if last == "T" else 1
    return 0


def algo_5_parity(hist):
    if len(hist) < 6: return 0
    s = sum(_to_bits(hist[-6:]))
    return 1 if s >= 4 else (-1 if s <= 2 else 0)


def algo_6_slope(hist):
    if len(hist) < 10: return 0
    bits = np.array(_to_bits(hist[-10:]), dtype=float)
    x = np.arange(len(bits), dtype=float)
    slope = float(np.polyfit(x, bits, 1)[0])
    return 1 if slope > 0.05 else (-1 if slope < -0.05 else 0)


def algo_7_volatility(hist):
    if len(hist) < 10: return 0
    return 1 if float(np.std(_to_bits(hist[-10:]))) > 0.45 else -1


def algo_8_mode(hist):
    if len(hist) < 20: return 0
    vals, counts = np.unique(_to_bits(hist[-20:]), return_counts=True)
    return 1 if int(vals[int(np.argmax(counts))]) == 1 else -1


def algo_9_quantile(hist):
    if len(hist) < 20: return 0
    bits = _to_bits(hist[-20:]); cur = bits[-1]
    q = float(np.mean(np.array(bits) <= cur))
    return 1 if q > 0.6 else (-1 if q < 0.4 else 0)


def algo_10_momentum(hist):
    if len(hist) < 6: return 0
    bits = _to_bits(hist)
    m = bits[-1] - bits[-6]
    return 1 if m > 0 else (-1 if m < 0 else 0)


def algo_11_ratio(hist):
    if len(hist) < 12: return 0
    ratio = float(np.mean(_to_bits(hist[-12:])))
    return 1 if ratio < 0.4 else (-1 if ratio > 0.6 else 0)


def algo_12_ewma_precision(hist):
    if len(hist) < 5: return 0
    bits = np.array(_to_bits(hist), dtype=float)
    ages = np.arange(len(bits) - 1, -1, -1, dtype=float)
    w = FDA["lambda"] ** ages
    w /= w.sum()
    ewma = float(np.sum(bits * w))
    bias = float(np.sum((bits - ewma) * w))
    score = ewma + bias * 0.5
    return 1 if score >= 0.5 else -1


ALGO_12 = [
    algo_1_markov, algo_2_ema, algo_3_rsi, algo_4_streak,
    algo_5_parity, algo_6_slope, algo_7_volatility, algo_8_mode,
    algo_9_quantile, algo_10_momentum, algo_11_ratio, algo_12_ewma_precision,
]


# ═══════════════════════════════════════════════════════
# JOYBOY36
# ═══════════════════════════════════════════════════════
JB_WEIGHTS = {"pattern": 1.15, "stat": 1.00, "counter": 0.95, "trend": 0.88}


def _jb_vote(pred: int, conf: float = 1.0, typ: str = "stat") -> Dict[str, Any]:
    return {"pred": pred, "conf": max(0.0, min(1.0, conf)), "type": typ}


def jb_01_trend(h):
    if len(h) < 5: return None
    r = sum(_to_bits(h[-5:])) / 5
    if r > 0.6:  return _jb_vote(1, r, "trend")
    if r < 0.4:  return _jb_vote(0, 1 - r, "trend")
    return None


def jb_02_revert(h):
    if len(h) < 8: return None
    r = sum(_to_bits(h[-8:])) / 8
    if r > 0.75: return _jb_vote(0, r, "counter")
    if r < 0.25: return _jb_vote(1, 1 - r, "counter")
    return None


def jb_03_momentum(h):
    if len(h) < 10: return None
    b = _to_bits(h)
    recent, old = sum(b[-5:]), sum(b[-10:-5])
    if recent - old >= 2: return _jb_vote(1, 1.0, "trend")
    if old - recent >= 2: return _jb_vote(0, 1.0, "trend")
    return None


def _jb_markov(h, order):
    if len(h) < order + 2: return None
    b = _to_bits(h)
    tail = tuple(b[-order:])
    counts = {0: 0, 1: 0}
    for i in range(order, len(b)):
        if tuple(b[i-order:i]) == tail:
            counts[b[i]] += 1
    tot = sum(counts.values())
    if tot == 0: return None
    if counts[1] > counts[0]: return _jb_vote(1, counts[1] / tot, "stat")
    if counts[0] > counts[1]: return _jb_vote(0, counts[0] / tot, "stat")
    return None


def jb_04_markov1(h): return _jb_markov(h, 1)
def jb_05_markov2(h): return _jb_markov(h, 2)
def jb_06_markov3(h): return _jb_markov(h, 3)


def jb_07_stk_follow(h):
    if len(h) < 3: return None
    last = h[-1]; n = 0
    for x in reversed(h):
        if x == last: n += 1
        else: break
    if 2 <= n <= 3:
        return _jb_vote(1 if last == "T" else 0, 1.0, "pattern")
    return None


def jb_08_stk_break(h):
    if len(h) < 4: return None
    last = h[-1]; n = 0
    for x in reversed(h):
        if x == last: n += 1
        else: break
    if 4 <= n <= 6:
        return _jb_vote(0 if last == "T" else 1, 1.0, "counter")
    return None


def jb_09_drago9(h):
    if len(h) < 7: return None
    last = h[-1]; n = 0
    for x in reversed(h):
        if x == last: n += 1
        else: break
    if n >= 7:
        return _jb_vote(1 if last == "T" else 0, 1.0, "pattern")
    return None


def jb_10_pingpong(h):
    if len(h) < 6: return None
    b = _to_bits(h[-6:])
    flips = sum(1 for i in range(1, len(b)) if b[i] != b[i-1])
    if flips == 5:
        return _jb_vote(1 - b[-1], 1.0, "pattern")
    return None


def jb_11_pattern46(h):
    if len(h) < 4: return None
    s = h[-4:]
    if s in ("TTXX", "XXTT"):
        return _jb_vote(1 if s[-1] == "X" else 0, 1.0, "pattern")
    return None


def jb_12_hotzone(h):
    if len(h) < 8: return None
    b = _to_bits(h)
    if sum(b[-4:]) > sum(b[-8:-4]): return _jb_vote(1, 1.0, "stat")
    if sum(b[-4:]) < sum(b[-8:-4]): return _jb_vote(0, 1.0, "stat")
    return None


def jb_13_runlen(h):
    if len(h) < 6: return None
    b = _to_bits(h)
    runs, cur = [], 1
    for i in range(1, len(b)):
        if b[i] == b[i-1]: cur += 1
        else: runs.append(cur); cur = 1
    runs.append(cur)
    avg = sum(runs[:-1]) / max(1, len(runs) - 1) if len(runs) > 1 else 1
    if runs[-1] >= 2 * avg and runs[-1] >= 3:
        return _jb_vote(1 - b[-1], 1.0, "counter")
    return None


def jb_14_bayesian(h):
    if len(h) < 4: return None
    b = _to_bits(h)
    w = [1.08 ** i for i in range(len(b))]
    s = sum(b[i] * w[i] for i in range(len(b))) / sum(w)
    return _jb_vote(1 if s > 0.5 else 0, abs(s - 0.5) * 2, "stat")


def jb_15_cycle_detect(h):
    if len(h) < 12: return None
    b = _to_bits(h)
    for L in range(1, 5):
        if len(b) < 2 * L: continue
        if b[-L:] == b[-2*L:-L]:
            return _jb_vote(1 if b[-L] == 1 else 0, 1.0, "pattern")
    return None


def jb_16_majority_short(h):
    if len(h) < 7: return None
    s = sum(_to_bits(h[-7:]))
    if s >= 5: return _jb_vote(1, s / 7, "trend")
    if s <= 2: return _jb_vote(0, (7 - s) / 7, "trend")
    return None


def _jb_ngram(h, n):
    if len(h) < n + 2: return None
    b = _to_bits(h)
    tail = tuple(b[-n:])
    counts = {0: 0, 1: 0}
    for i in range(n, len(b)):
        if tuple(b[i-n:i]) == tail:
            counts[b[i]] += 1
    tot = sum(counts.values())
    if tot == 0: return None
    if counts[1] > counts[0]: return _jb_vote(1, counts[1] / tot, "stat")
    if counts[0] > counts[1]: return _jb_vote(0, counts[0] / tot, "stat")
    return None


def jb_17_ngram2(h): return _jb_ngram(h, 2)
def jb_18_ngram3(h): return _jb_ngram(h, 3)
def jb_19_ngram4(h): return _jb_ngram(h, 4)
def jb_20_ngram5(h): return _jb_ngram(h, 5)


def jb_21_markov4(h): return _jb_markov(h, 4)
def jb_22_markov5(h): return _jb_markov(h, 5)
def jb_23_markov6(h): return _jb_markov(h, 6)


def jb_24_cau_bet(h):
    if len(h) < 4: return None
    last = h[-1]; n = 0
    for x in reversed(h):
        if x == last: n += 1
        else: break
    if n >= 8: return _jb_vote(0 if last == "T" else 1, 1.0, "counter")
    if n >= 4: return _jb_vote(1 if last == "T" else 0, 1.0, "pattern")
    return None


def jb_25_cau_11(h):
    if len(h) < 10: return None
    b = _to_bits(h[-10:])
    flips = sum(1 for i in range(1, len(b)) if b[i] != b[i-1])
    if flips / 9 >= 0.85:
        return _jb_vote(1 - b[-1], 1.0, "pattern")
    return None


def _jb_shape(h, shape):
    total = sum(shape)
    if len(h) < total * 2: return None
    b = _to_bits(h[-(total * 2):])
    idx = 0
    blocks = []
    for v in shape:
        blocks.append(b[idx:idx+v]); idx += v
    for blk in blocks:
        if len(set(blk)) != 1: return None
    vals = [blk[0] for blk in blocks]
    if all(vals[i] != vals[i+1] for i in range(len(vals)-1)):
        return _jb_vote(vals[0], 1.0, "pattern")
    return None


def jb_26_cau_22(h): return _jb_shape(h, [2, 2])
def jb_27_cau_33(h): return _jb_shape(h, [3, 3])
def jb_28_cau_313(h): return _jb_shape(h, [3, 1, 3])
def jb_29_cau_212(h): return _jb_shape(h, [2, 1, 2])

def jb_30_shape_22(h): return _jb_shape(h, [2, 2])
def jb_31_shape_33(h): return _jb_shape(h, [3, 3])
def jb_32_shape_44(h): return _jb_shape(h, [4, 4])
def jb_33_shape_313(h): return _jb_shape(h, [3, 1, 3])
def jb_34_shape_212(h): return _jb_shape(h, [2, 1, 2])


def jb_35_mean_revert(h):
    if len(h) < 20: return None
    r = sum(_to_bits(h[-20:])) / 20
    if r >= 0.65: return _jb_vote(0, r, "counter")
    if r <= 0.35: return _jb_vote(1, 1 - r, "counter")
    return None


def jb_36_freq_shift(h):
    if len(h) < 16: return None
    b = _to_bits(h)
    if sum(b[-8:]) > sum(b[-16:-8]): return _jb_vote(1, 1.0, "stat")
    if sum(b[-8:]) < sum(b[-16:-8]): return _jb_vote(0, 1.0, "stat")
    return None


JB_36 = [
    jb_01_trend, jb_02_revert, jb_03_momentum, jb_04_markov1, jb_05_markov2,
    jb_06_markov3, jb_07_stk_follow, jb_08_stk_break, jb_09_drago9,
    jb_10_pingpong, jb_11_pattern46, jb_12_hotzone, jb_13_runlen,
    jb_14_bayesian, jb_15_cycle_detect, jb_16_majority_short,
    jb_17_ngram2, jb_18_ngram3, jb_19_ngram4, jb_20_ngram5,
    jb_21_markov4, jb_22_markov5, jb_23_markov6, jb_24_cau_bet,
    jb_25_cau_11, jb_26_cau_22, jb_27_cau_33, jb_28_cau_313,
    jb_29_cau_212, jb_30_shape_22, jb_31_shape_33, jb_32_shape_44,
    jb_33_shape_313, jb_34_shape_212, jb_35_mean_revert, jb_36_freq_shift,
]


# ═══════════════════════════════════════════════════════
# ENGINE HỢP NHẤT: JOYBOY36 + FAST-DECAY 12
# ═══════════════════════════════════════════════════════
def predict_unified(hist: List[str]) -> Tuple[Optional[str], float]:
    """
    Engine duy nhất: kết hợp 36 thuật toán JoyBoy + 12 thuật toán Fast-Decay.
    - JoyBoy36: vote có trọng số theo type (pattern 1.15, stat 1.0, counter 0.95, trend 0.88)
    - Fast-Decay 12: vote có trọng số decay (half-life=8) + precision
    - Tổng hợp: score_T vs score_X
    """
    if len(hist) < 5:
        return (None, 0.0)

    # 1) JOYBOY36
    jb_scores = {0: 0.0, 1: 0.0}
    jb_votes = 0
    for fn in JB_36:
        try:
            v = fn(hist)
        except Exception:
            v = None
        if v is None: continue
        jb_votes += 1
        w = JB_WEIGHTS.get(v["type"], 1.0)
        jb_scores[v["pred"]] += v["conf"] * w

    # 2) FAST-DECAY 12
    fd_votes = np.array([fn(hist) for fn in ALGO_12], dtype=float)
    ages = np.arange(len(fd_votes) - 1, -1, -1, dtype=float)
    decay_w = FDA["lambda"] ** ages
    precision_w = np.abs(fd_votes) + FDA["prec_weight"]
    w_fd = decay_w * precision_w
    s_fd = float(w_fd.sum())
    if s_fd > 0:
        w_fd /= s_fd
        fd_score = float(np.sum(fd_votes * w_fd))  # -1..1
    else:
        fd_score = 0.0

    # Normalize JoyBoy scores về dạng "score_T - score_X" tỉ lệ
    jb_total = jb_scores[0] + jb_scores[1]
    if jb_total > 0:
        jb_diff = (jb_scores[1] - jb_scores[0]) / jb_total  # -1..1
    else:
        jb_diff = 0.0

    # 3) Tổng hợp: JoyBoy36 (60%) + Fast-Decay12 (40%)
    combined = jb_diff * 0.6 + fd_score * 0.4

    pred = "T" if combined >= 0 else "X"
    conf = (combined + 1.0) / 2.0  # 0..1
    conf = min(max(conf, 0.0), 0.99)

    if REVERSE_MODE:
        pred = "X" if pred == "T" else "T"

    return (pred, round(conf * 100.0, 1))


# ═══════════════════════════════════════════════════════
# PARSE & FETCH
# ═══════════════════════════════════════════════════════
_cache: Dict[str, Dict[str, Any]] = {
    "hu": {"rows": None, "ts": 0.0},
    "md5": {"rows": None, "ts": 0.0},
}

BROWSER_HEADERS = {
    "User-Agent": "Mozilla/5.0 (Linux; Android 10; K) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Mobile Safari/537.36",
    "Accept": "application/json, text/plain, */*",
    "Referer": "https://tele68.com/",
    "Origin": "https://tele68.com",
}


def _norm_tx(v):
    if v is None: return None
    if isinstance(v, bool): return "T" if v else "X"
    if isinstance(v, (int, float)):
        if int(v) == 1: return "T"
        if int(v) == 0: return "X"
        return None
    s = str(v).strip().upper()
    if s in ("T", "TAI", "BIG", "1", "TRUE"): return "T"
    if s in ("X", "XIU", "SMALL", "0", "FALSE"): return "X"
    if "TAI" in s and "XIU" not in s: return "T"
    if "XIU" in s: return "X"
    return None


def _extract_rows(payload):
    items = []
    if isinstance(payload, list):
        items = [x for x in payload if isinstance(x, dict)]
    elif isinstance(payload, dict):
        for k in ("list", "data", "history", "items", "records", "sessions"):
            if isinstance(payload.get(k), list):
                items = [x for x in payload[k] if isinstance(x, dict)]
                break

    rows = []
    for it in items:
        raw_res = it.get("resultTruyenThong") or it.get("ket_qua") or it.get("result")
        tx = _norm_tx(raw_res)

        dices = []
        raw_dice = it.get("dices") or it.get("xuc_xac") or it.get("dice")
        if isinstance(raw_dice, (list, tuple)):
            for x in raw_dice[:3]:
                try:
                    iv = int(x)
                    if 1 <= iv <= 6: dices.append(iv)
                except Exception: pass

        raw_tot = it.get("point") if it.get("point") is not None else it.get("tong")
        tot = None
        if raw_tot is not None:
            try: tot = int(float(raw_tot))
            except Exception: tot = None
        if tot is None and len(dices) == 3: tot = sum(dices)
        if tx is None and tot is not None: tx = "T" if tot >= 11 else "X"
        if tx not in ("T", "X"): continue

        raw_id = it.get("id")
        if raw_id is None:
            for alt in ("phien", "session", "sessionId", "round"):
                if it.get(alt) is not None:
                    raw_id = it.get(alt); break
        if raw_id is not None and str(raw_id).strip() != "":
            m = re.search(r"\d+", str(raw_id))
            pid = int(m.group(0)) if m else str(raw_id).strip()
        else:
            continue

        d1 = dices[0] if len(dices) >= 1 else None
        d2 = dices[1] if len(dices) >= 2 else None
        d3 = dices[2] if len(dices) >= 3 else None
        chi_tiet = f"{d1}-{d2}-{d3}" if (d1 and d2 and d3) else ""
        ket_qua_label = "Tài" if tx == "T" else "Xỉu"
        thoi_gian = str(it.get("thoi_gian") or it.get("time") or "")

        rows.append({
            "phien": pid, "xuc_xac": dices,
            "xuc_xac1": d1, "xuc_xac2": d2, "xuc_xac3": d3,
            "tong": tot, "ket_qua": ket_qua_label,
            "thoi_gian": thoi_gian, "tx": tx, "chi_tiet": chi_tiet,
        })

    if rows and all(isinstance(r["phien"], int) for r in rows):
        rows.sort(key=lambda r: r["phien"])

    seen = set(); uniq = []
    for r in rows:
        k = str(r["phien"])
        if k in seen: continue
        seen.add(k); uniq.append(r)
    return uniq


def _fetch(channel, force=False):
    base_url = HU_UPSTREAM if channel == "hu" else MD5_UPSTREAM
    slot = _cache[channel]; now = time.time()
    if not force and slot["rows"] is not None and (now - slot["ts"]) < CACHE_TTL:
        return slot["rows"]
    if not base_url: return slot["rows"]
    sep = "&" if "?" in base_url else "?"
    url = f"{base_url}{sep}_t={int(now * 1000)}"

    for attempt in range(1, HTTP_RETRIES + 1):
        try:
            resp = requests.get(url, headers=BROWSER_HEADERS, timeout=HTTP_TIMEOUT)
            resp.raise_for_status()
            rows = _extract_rows(resp.json())
            if rows:
                if len(rows) > TARGET_SESSIONS: rows = rows[-TARGET_SESSIONS:]
                slot["rows"] = rows; slot["ts"] = now
                return rows
        except Exception as exc:
            log.warning("[%s] attempt %d failed: %s", channel, attempt, type(exc).__name__)
            if attempt < HTTP_RETRIES: time.sleep(0.5 * attempt)
    return slot["rows"]


# ═══════════════════════════════════════════════════════
# BUILD JSON
# ═══════════════════════════════════════════════════════
def _next_phien(phien_val):
    if isinstance(phien_val, int): return phien_val + 1
    m = re.search(r"\d+", str(phien_val or ""))
    return (int(m.group(0)) + 1) if m else None


def _build_predict(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    last = rows[-1]
    seq = [r["tx"] for r in rows]
    pred_tx, ti_le = predict_unified(seq)
    if pred_tx is None:
        pred_tx = "T" if seq.count("T") >= seq.count("X") else "X"
        ti_le = 50.0

    return {
        "phien": last["phien"],
        "ket_qua": "TÀI" if last["tx"] == "T" else "XỈU",
        "chi_tiet": last["chi_tiet"],
        "tong": last["tong"],
        "phien du doan": _next_phien(last["phien"]),
        "du_doan": "TAI" if pred_tx == "T" else "XIU",
        "ti_le": ti_le,
        "cau": "".join(seq[-20:]),
        "credit": CREDIT,
        "engine": "JOYBOY36+FAST12",
    }


def _build_thongke(rows: List[Dict[str, Any]], pred_now: Dict[str, Any]) -> Dict[str, Any]:
    seq = [r["tx"] for r in rows]
    if len(seq) <= MIN_HIST_STATS:
        return {
            "tong_phien": len(rows), "dung": 0, "sai": 0,
            "ty_le_dung": 0.0, "danh_sach": [],
        }

    dung = 0; sai = 0; evals = []
    for i in range(MIN_HIST_STATS, len(seq)):
        sub = seq[:i]
        p_tx, conf = predict_unified(sub)
        if p_tx is None: continue
        actual_tx = seq[i]
        ok = (p_tx == actual_tx)
        if ok: dung += 1
        else: sai += 1
        actual_label = "TAI" if actual_tx == "T" else "XIU"
        evals.append({
            "phien du doan": rows[i]["phien"],
            "du_doan": "TAI" if p_tx == "T" else "XIU",
            "ti_le": conf,
            "kết quả": f"{actual_label} {'✅️' if ok else '❌️'}",
        })

    danh_sach = []
    if pred_now.get("phien du doan") is not None:
        danh_sach.append({
            "phien du doan": pred_now["phien du doan"],
            "du_doan": pred_now["du_doan"],
            "ti_le": pred_now["ti_le"],
            "kết quả": "Đang chờ ⏳",
        })
    danh_sach.extend(reversed(evals[-30:]))

    tong_lan = dung + sai
    ty_le_dung = round((dung / tong_lan) * 100.0, 1) if tong_lan > 0 else 0.0

    return {
        "tong_phien": len(rows), "dung": dung, "sai": sai,
        "ty_le_dung": ty_le_dung, "danh_sach": danh_sach,
    }


def _build_history(rows, limit_raw=None):
    view = rows
    if limit_raw:
        try: view = rows[-max(1, int(limit_raw)):]
        except ValueError: pass
    return [
        {
            "phien": str(r["phien"]), "xuc_xac": r["xuc_xac"],
            "xuc_xac1": r["xuc_xac1"], "xuc_xac2": r["xuc_xac2"],
            "xuc_xac3": r["xuc_xac3"], "tong": r["tong"],
            "ket_qua": r["ket_qua"], "thoi_gian": r["thoi_gian"],
        }
        for r in reversed(view)
    ]


# ═══════════════════════════════════════════════════════
# GIAO DIỆN + PIP NGOÀI APP
# ═══════════════════════════════════════════════════════
HTML_TEMPLATE = r"""
<!DOCTYPE html>
<html lang="vi">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0, maximum-scale=1.0, user-scalable=no">
<title>LC79 Tài Xỉu AI • Neo Brutalism</title>
<meta name="theme-color" content="#F0F0F0">
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Mono:wght@700&display=swap');
*{box-sizing:border-box;margin:0;padding:0;font-family:'Space Mono','Courier New',monospace;user-select:none;-webkit-user-select:none;}
html,body{width:100%;height:100%;overflow-x:hidden;background:#F0F0F0;}
body{padding:16px 12px 40px;display:flex;justify-content:center;}
.wrap{width:100%;max-width:480px;}
.brand{text-align:center;margin-bottom:14px;}
.brand h1{font-size:22px;font-weight:900;letter-spacing:2px;text-transform:uppercase;background:#FFFF00;display:inline-block;padding:6px 14px;border:3px solid #000;box-shadow:4px 4px 0 #000;}
.brand p{font-size:10px;color:#555;margin-top:8px;font-weight:700;letter-spacing:1px;text-transform:uppercase;}
.tabs{display:flex;gap:0;margin-bottom:14px;border:3px solid #000;box-shadow:4px 4px 0 #000;}
.tab{flex:1;padding:12px 10px;text-align:center;font-size:12px;font-weight:900;letter-spacing:.5px;cursor:pointer;color:#000;background:#FFF;text-transform:uppercase;transition:.15s;}
.tab.active{background:#00FF00;}
.tab+.tab{border-left:3px solid #000;}
.card{background:#FFF;border:3px solid #000;box-shadow:6px 6px 0 #000;padding:16px;margin-bottom:14px;}
.pred-label{font-size:10px;color:#000;text-transform:uppercase;letter-spacing:2px;text-align:center;margin-bottom:12px;font-weight:900;background:#FFFF00;display:inline-block;padding:3px 8px;border:2px solid #000;margin-left:50%;transform:translateX(-50%);}
.pred-side{text-align:center;font-size:52px;font-weight:900;line-height:1;letter-spacing:3px;padding:8px 0;transition:.3s;}
.pred-side.tai{color:#FF2222;text-shadow:3px 3px 0 #000;}
.pred-side.xiu{color:#0066FF;text-shadow:3px 3px 0 #000;}
.pred-side.waiting{font-size:18px;color:#888;letter-spacing:1px;}
.conf-wrap{display:flex;align-items:center;justify-content:center;gap:10px;margin-top:12px;}
.conf-chip{display:inline-flex;align-items:center;gap:8px;padding:6px 12px;background:#F0F0F0;border:2px solid #000;box-shadow:2px 2px 0 #000;}
.conf-chip .lbl{font-size:10px;color:#000;text-transform:uppercase;letter-spacing:1px;font-weight:900;}
.conf-chip .val{font-size:14px;font-weight:900;color:#000;}
.conf-bar{width:90px;height:8px;background:#FFF;border:2px solid #000;overflow:hidden;}
.conf-fill{height:100%;width:0%;background:#00FF00;transition:width .5s;}
.fire-tag{display:none;margin-left:6px;font-size:16px;}
.fire-tag.show{display:inline;}
.grid{display:grid;grid-template-columns:1fr 1fr;gap:8px;margin-top:16px;}
.info{background:#F0F0F0;border:2px solid #000;padding:8px 10px;box-shadow:2px 2px 0 #000;}
.info .k{font-size:9px;color:#000;text-transform:uppercase;letter-spacing:1px;font-weight:900;margin-bottom:3px;}
.info .v{font-size:14px;font-weight:900;letter-spacing:.5px;color:#000;}
.v.tai{color:#FF2222;} .v.xiu{color:#0066FF;} .v.ok{color:#00AA00;} .v.bad{color:#CC0000;}
.cau-box{margin-top:16px;}
.cau-title{font-size:10px;color:#000;text-transform:uppercase;letter-spacing:2px;font-weight:900;margin-bottom:8px;padding-left:8px;border-left:4px solid #000;}
.cau-list{display:flex;flex-wrap:wrap;gap:4px;}
.cau-cell{width:26px;height:26px;display:flex;align-items:center;justify-content:center;font-size:11px;font-weight:900;border:2px solid #000;}
.cau-cell.t{background:#FF5555;color:#000;}
.cau-cell.x{background:#55AAFF;color:#000;}
.stats-box{margin-top:16px;padding:10px;background:#F0F0F0;border:2px solid #000;box-shadow:2px 2px 0 #000;}
.stats-title{font-size:10px;color:#000;text-transform:uppercase;letter-spacing:2px;font-weight:900;margin-bottom:8px;padding-left:8px;border-left:4px solid #000;}
.stats-row{display:flex;gap:6px;margin-bottom:8px;}
.stat-pill{flex:1;text-align:center;padding:6px;background:#FFF;border:2px solid #000;box-shadow:2px 2px 0 #000;}
.stat-pill .num{font-size:16px;font-weight:900;}
.stat-pill .lbl{font-size:9px;color:#000;text-transform:uppercase;letter-spacing:.5px;margin-top:2px;font-weight:900;}
.stat-pill.win .num{color:#00AA00;} .stat-pill.loss .num{color:#CC0000;} .stat-pill.rate .num{color:#FF8800;}
.recent-wrap{margin-top:8px;}
.recent-sub{font-size:9px;color:#000;text-transform:uppercase;letter-spacing:1px;font-weight:900;margin-bottom:5px;}
.recent-list{display:flex;gap:4px;flex-wrap:wrap;}
.recent-cell{width:24px;height:24px;display:flex;align-items:center;justify-content:center;font-size:11px;font-weight:900;border:2px solid #000;color:#000;}
.recent-cell.ok{background:#00FF00;} .recent-cell.bad{background:#FF5555;}
.copy-btn{display:flex;align-items:center;justify-content:center;gap:8px;width:100%;margin-top:14px;padding:11px;background:#FFFF00;border:3px solid #000;color:#000;font-weight:900;font-size:13px;cursor:pointer;box-shadow:4px 4px 0 #000;text-transform:uppercase;}
.copy-btn:active{transform:translate(4px,4px);box-shadow:0 0 0 #000;}
.err{background:#FF5555;border:3px solid #000;color:#000;padding:10px 14px;font-size:12px;margin-bottom:12px;font-weight:900;box-shadow:4px 4px 0 #000;text-transform:uppercase;}
.foot{text-align:center;font-size:11px;color:#555;margin-top:14px;font-weight:700;}
.dot{display:inline-block;width:8px;height:8px;background:#00AA00;border:2px solid #000;margin-right:6px;vertical-align:middle;}
.credit{margin-top:8px;font-size:11px;color:#000;font-weight:900;background:#FFFF00;display:inline-block;padding:3px 10px;border:2px solid #000;box-shadow:2px 2px 0 #000;}
.toast{position:fixed;bottom:24px;left:50%;transform:translateX(-50%) translateY(80px);background:#000;color:#FFFF00;padding:12px 20px;border:3px solid #FFFF00;font-size:13px;font-weight:900;box-shadow:4px 4px 0 #FFFF00;opacity:0;transition:.3s;z-index:9999;pointer-events:none;text-transform:uppercase;max-width:90%;}
.toast.show{opacity:1;transform:translateX(-50%) translateY(0);}

/* ═══ PIP FAB ═══ */
#pipFAB{position:fixed;right:14px;bottom:80px;width:56px;height:56px;border-radius:50%;background:#FFFF00;border:3px solid #000;box-shadow:4px 4px 0 #000;display:flex;align-items:center;justify-content:center;font-size:26px;cursor:pointer;z-index:9998;transition:.15s;}
#pipFAB:active{transform:translate(3px,3px);box-shadow:1px 1px 0 #000;}
#pipFAB.on{background:#00FF00;}

/* ═══ FALLBACK FLOATING (khi không hỗ trợ Document PiP) ═══ */
#pipWin{position:fixed;right:14px;bottom:150px;width:170px;background:#FFF;border:3px solid #000;box-shadow:6px 6px 0 #000;z-index:9997;display:none;touch-action:none;}
#pipWin.show{display:block;}
.pip-head{background:#000;color:#FFFF00;font-size:10px;font-weight:900;padding:4px 8px;display:flex;justify-content:space-between;align-items:center;cursor:move;text-transform:uppercase;letter-spacing:1px;}
.pip-head .close{background:#FF2222;color:#FFF;border:2px solid #000;width:18px;height:18px;display:flex;align-items:center;justify-content:center;font-size:12px;cursor:pointer;line-height:1;}
.pip-body{padding:8px;}
.pip-side{font-size:30px;font-weight:900;text-align:center;line-height:1;letter-spacing:2px;margin-bottom:4px;}
.pip-side.tai{color:#FF2222;text-shadow:2px 2px 0 #000;}
.pip-side.xiu{color:#0066FF;text-shadow:2px 2px 0 #000;}
.pip-side.waiting{font-size:14px;color:#888;}
.pip-meta{font-size:9px;color:#000;font-weight:900;text-align:center;margin-top:4px;letter-spacing:.5px;text-transform:uppercase;}
.pip-conf{font-size:11px;font-weight:900;text-align:center;margin-top:2px;}
.pip-conf .fire{color:#FF8800;}
.pip-bang{font-size:8px;text-align:center;background:#FFFF00;border-top:2px solid #000;padding:2px;font-weight:900;text-transform:uppercase;letter-spacing:1px;}
</style>
</head>
<body>
<div class="wrap">
  <div class="brand">
    <h1>🎲 LC79 TÀI XỈU AI</h1>
    <p>JOYBOY36 + FAST-DECAY 12 • PIP NỔI</p>
  </div>

  <div class="tabs">
    <div class="tab active" data-bang="hu" onclick="switchTab('hu')">🎯 HŨ</div>
    <div class="tab" data-bang="md5" onclick="switchTab('md5')">💎 MD5</div>
  </div>

  <div id="errorBox"></div>

  <div class="card">
    <div class="pred-label">▸ Dự Đoán Phiên Tiếp ◂</div>
    <div id="predSide" class="pred-side waiting">Đang tải...</div>
    <div class="conf-wrap" id="confWrap" style="display:none">
      <div class="conf-chip">
        <span class="lbl">Tin cậy</span>
        <div class="conf-bar"><div class="conf-fill" id="confFill"></div></div>
        <span class="val" id="confVal">0%</span>
        <span class="fire-tag" id="fireTag">🔥</span>
      </div>
    </div>

    <div class="grid">
      <div class="info"><div class="k">Phiên dự đoán</div><div class="v" id="phienDuDoan">--</div></div>
      <div class="info"><div class="k">Phiên trước</div><div class="v" id="phien">--</div></div>
      <div class="info"><div class="k">Kết quả trước</div><div class="v" id="ketqua">--</div></div>
      <div class="info"><div class="k">Xúc xắc / Tổng</div><div class="v" id="xucxac">--</div></div>
      <div class="info"><div class="k">Ván trước</div><div class="v" id="vantruoc">--</div></div>
      <div class="info"><div class="k">Cập nhật</div><div class="v" id="thoigian">--</div></div>
    </div>

    <div class="cau-box">
      <div class="cau-title">CẦU 20 PHIÊN GẦN NHẤT</div>
      <div class="cau-list" id="cauList"></div>
    </div>

    <div class="stats-box">
      <div class="stats-title" id="statsTitle">THỐNG KÊ</div>
      <div class="stats-row">
        <div class="stat-pill win"><div class="num" id="stWin">0</div><div class="lbl">Đúng</div></div>
        <div class="stat-pill loss"><div class="num" id="stLoss">0</div><div class="lbl">Sai</div></div>
        <div class="stat-pill rate"><div class="num" id="stRate">0%</div><div class="lbl">Tỉ lệ</div></div>
      </div>
      <div class="recent-wrap" id="recentWrap" style="display:none">
        <div class="recent-sub">10 PHIÊN GẦN NHẤT</div>
        <div class="recent-list" id="stRecent"></div>
      </div>
    </div>

    <button class="copy-btn" onclick="copyResult()">📋 Copy Dự Đoán</button>
  </div>

  <div class="foot">
    <div><span class="dot"></span>Auto 1s</div>
    <div class="credit" id="credit"></div>
  </div>
</div>

<div id="pipFAB" title="Bật PIP nổi">🎈</div>

<div id="pipWin">
  <div class="pip-head" id="pipHead">
    <span>🎈 PIP</span>
    <span class="close" onclick="closePipFallback()">×</span>
  </div>
  <div class="pip-body">
    <div class="pip-side waiting" id="pipSide">--</div>
    <div class="pip-meta" id="pipMeta">--</div>
    <div class="pip-conf" id="pipConf">--</div>
  </div>
  <div class="pip-bang" id="pipBang">HŨ</div>
</div>

<div id="toast" class="toast"></div>

<script>
let currentBang = 'hu';
let pipActive = false;
let pipDocWin = null;    // Document Picture-in-Picture window (nếu hỗ trợ)
let lastData = null;

function showToast(msg) {
  const t = document.getElementById('toast');
  t.textContent = msg;
  t.classList.add('show');
  setTimeout(() => t.classList.remove('show'), 2500);
}

function switchTab(bang) {
  if (bang === currentBang) return;
  currentBang = bang;
  document.querySelectorAll('.tab').forEach(t => t.classList.toggle('active', t.dataset.bang === bang));
  const p = document.getElementById('predSide');
  p.className = 'pred-side waiting';
  p.textContent = 'Đang tải...';
  document.getElementById('confWrap').style.display = 'none';
  fetchData();
}

function copyResult() {
  const p = document.getElementById('predSide').textContent;
  const ph = document.getElementById('phienDuDoan').textContent;
  const conf = document.getElementById('confVal').textContent;
  if (p === 'Đang tải...' || p === 'Đang chờ...') return;
  const text = `LC79 ${currentBang.toUpperCase()} | Phiên ${ph} | ${p} | Tin cậy: ${conf}`;
  navigator.clipboard.writeText(text).then(() => showToast('✅ Đã copy: ' + text));
}

function pad2(n) { return String(n).padStart(2, '0'); }

async function fetchData() {
  const base = currentBang === 'md5' ? '/api/md5' : '/api/hu';
  try {
    const [rPred, rStats] = await Promise.all([
      fetch(base),
      fetch(base + '/thongke'),
    ]);
    const d = await rPred.json();
    const s = await rStats.json();
    if (d.success === false) {
      document.getElementById('errorBox').innerHTML = `<div class="err">⚠️ ${d.error || 'Lỗi dữ liệu'}</div>`;
      return;
    }
    document.getElementById('errorBox').innerHTML = '';
    lastData = d;
    render(d, s);
    updatePip(d);
  } catch (e) {
    document.getElementById('errorBox').innerHTML = '<div class="err">⚠️ Không kết nối server</div>';
  }
}

function render(d, s) {
  const p = document.getElementById('predSide');
  p.textContent = d.du_doan === 'TAI' ? 'TÀI' : 'XỈU';
  p.className = 'pred-side ' + (d.du_doan === 'TAI' ? 'tai' : 'xiu');

  document.getElementById('confWrap').style.display = 'flex';
  const rate = Number(d.ti_le || 0);
  document.getElementById('confVal').textContent = rate + '%';
  document.getElementById('confFill').style.width = Math.min(100, Math.max(0, rate)) + '%';
  const fire = document.getElementById('fireTag');
  fire.classList.toggle('show', rate >= 80);

  document.getElementById('phienDuDoan').textContent = '#' + (d['phien du doan'] ?? '--');
  document.getElementById('phien').textContent = '#' + (d.phien ?? '--');

  const kq = document.getElementById('ketqua');
  kq.textContent = d.ket_qua || '--';
  kq.className = 'v ' + (d.ket_qua === 'TÀI' ? 'tai' : 'xiu');

  document.getElementById('xucxac').textContent = `${d.chi_tiet || '--'} (${d.tong ?? '--'})`;

  const now = new Date();
  document.getElementById('thoigian').textContent = `${pad2(now.getHours())}:${pad2(now.getMinutes())}:${pad2(now.getSeconds())}`;
  document.getElementById('credit').textContent = '👑 ' + (d.credit || '');

  document.getElementById('cauList').innerHTML = (d.cau || '').split('').map(c =>
    `<div class="cau-cell ${c === 'T' ? 't' : 'x'}">${c}</div>`
  ).join('');

  if (s && s.dung !== undefined) {
    const tongPhien = s.tong_phien || 0;
    document.getElementById('statsTitle').textContent = tongPhien > 10
      ? `THỐNG KÊ (${tongPhien} PHIÊN)`
      : 'THỐNG KÊ (>10 PHIÊN)';
    document.getElementById('stWin').textContent = s.dung || 0;
    document.getElementById('stLoss').textContent = s.sai || 0;
    document.getElementById('stRate').textContent = (s.ty_le_dung || 0) + '%';

    const doneList = (s.danh_sach || []).filter(item => {
      const kqStr = String(item['kết quả'] || '');
      return kqStr.includes('✅') || kqStr.includes('❌');
    });

    const vt = document.getElementById('vantruoc');
    if (doneList.length > 0) {
      const lastOk = String(doneList[0]['kết quả'] || '').includes('✅');
      vt.textContent = lastOk ? 'ĐÚNG ✓' : 'SAI ✕';
      vt.className = 'v ' + (lastOk ? 'ok' : 'bad');
    } else {
      vt.textContent = '--';
      vt.className = 'v';
    }

    const recent10 = doneList.slice(0, 10).reverse().map(item =>
      String(item['kết quả'] || '').includes('✅')
    );

    const recentWrap = document.getElementById('recentWrap');
    if (recent10.length > 0) {
      recentWrap.style.display = 'block';
      document.getElementById('stRecent').innerHTML = recent10.map(ok =>
        `<div class="recent-cell ${ok ? 'ok' : 'bad'}">${ok ? '✓' : '✕'}</div>`
      ).join('');
    } else {
      recentWrap.style.display = 'none';
    }
  }
}

/* ═══════════════════════════════════════════════════════
   PIP NGOÀI APP — Document Picture-in-Picture API
   (nổi trên cả app khác, hoạt động khi chuyển tab/app)
   ═══════════════════════════════════════════════════════ */
async function togglePip() {
  if (pipActive) {
    await closePip();
    return;
  }
  // Ưu tiên Document Picture-in-Picture API (Chrome/Edge 116+)
  if ('documentPictureInPicture' in window) {
    try {
      await openDocumentPip();
      return;
    } catch (e) {
      console.warn('Document PiP failed:', e);
      showToast('⚠️ PiP lỗi, dùng cửa sổ nổi');
    }
  }
  // Fallback: cửa sổ nổi trong trang
  openFallbackPip();
}

async function openDocumentPip() {
  const pipWin = await documentPictureInPicture.requestWindow({
    width: 220,
    height: 240,
  });

  // Copy styles
  pipWin.document.head.innerHTML = `
    <meta charset="UTF-8">
    <style>
      *{box-sizing:border-box;margin:0;padding:0;font-family:'Space Mono','Courier New',monospace;user-select:none;}
      html,body{width:100%;height:100%;overflow:hidden;background:#FFF;}
      body{display:flex;flex-direction:column;}
      .pip-head{background:#000;color:#FFFF00;font-size:10px;font-weight:900;padding:5px 10px;text-transform:uppercase;letter-spacing:1px;display:flex;justify-content:space-between;align-items:center;flex-shrink:0;}
      .pip-head .dot{display:inline-block;width:8px;height:8px;background:#00FF00;border:2px solid #000;margin-right:6px;vertical-align:middle;animation:pulse 1.2s infinite;}
      @keyframes pulse{0%,100%{opacity:1}50%{opacity:.4}}
      .pip-body{flex:1;display:flex;flex-direction:column;justify-content:center;align-items:center;padding:10px;background:#FFF;}
      .pip-side{font-size:52px;font-weight:900;line-height:1;letter-spacing:3px;padding:8px 0;text-align:center;}
      .pip-side.tai{color:#FF2222;text-shadow:3px 3px 0 #000;}
      .pip-side.xiu{color:#0066FF;text-shadow:3px 3px 0 #000;}
      .pip-side.waiting{font-size:16px;color:#888;}
      .pip-meta{font-size:11px;color:#000;font-weight:900;text-align:center;margin-top:8px;letter-spacing:.5px;text-transform:uppercase;}
      .pip-conf{font-size:14px;font-weight:900;text-align:center;margin-top:6px;padding:4px 10px;background:#F0F0F0;border:2px solid #000;}
      .pip-conf .fire{color:#FF8800;}
      .pip-bang{font-size:10px;text-align:center;background:#FFFF00;border-top:2px solid #000;padding:4px;font-weight:900;text-transform:uppercase;letter-spacing:1px;flex-shrink:0;}
    </style>
  `;
  pipWin.document.body.innerHTML = `
    <div class="pip-head"><span><span class="dot"></span>LC79 LIVE</span><span id="pipTime">--:--:--</span></div>
    <div class="pip-body">
      <div class="pip-side waiting" id="pipSide">--</div>
      <div class="pip-meta" id="pipMeta">--</div>
      <div class="pip-conf" id="pipConf">--</div>
    </div>
    <div class="pip-bang" id="pipBang">HŨ</div>
  `;

  pipDocWin = pipWin;
  pipActive = true;
  document.getElementById('pipFAB').classList.add('on');

  // Update lần đầu
  if (lastData) updatePip(lastData);

  // Khi người dùng đóng PiP
  pipWin.addEventListener('pagehide', () => {
    pipDocWin = null;
    pipActive = false;
    document.getElementById('pipFAB').classList.remove('on');
  });
}

function openFallbackPip() {
  pipActive = true;
  document.getElementById('pipFAB').classList.add('on');
  document.getElementById('pipWin').classList.add('show');
  if (lastData) updatePip(lastData);
}

async function closePip() {
  if (pipDocWin) {
    try { pipDocWin.close(); } catch(e) {}
    pipDocWin = null;
  }
  pipActive = false;
  document.getElementById('pipFAB').classList.remove('on');
  document.getElementById('pipWin').classList.remove('show');
}

function closePipFallback() {
  closePip();
}

function updatePip(d) {
  if (!pipActive || !d) return;

  const sideText = d.du_doan === 'TAI' ? 'TÀI' : 'XỈU';
  const sideClass = d.du_doan === 'TAI' ? 'tai' : 'xiu';
  const rate = Number(d.ti_le || 0);
  const fireStr = rate >= 80 ? ' 🔥' : '';
  const metaText = `#${d['phien du doan'] ?? '--'} • ${d.ket_qua || '--'}`;
  const bangText = currentBang.toUpperCase();
  const now = new Date();
  const timeStr = `${pad2(now.getHours())}:${pad2(now.getMinutes())}:${pad2(now.getSeconds())}`;

  // Update Document PiP window nếu có
  if (pipDocWin && !pipDocWin.closed) {
    const doc = pipDocWin.document;
    const s = doc.getElementById('pipSide');
    if (s) { s.textContent = sideText; s.className = 'pip-side ' + sideClass; }
    const m = doc.getElementById('pipMeta');
    if (m) m.textContent = metaText;
    const c = doc.getElementById('pipConf');
    if (c) c.innerHTML = `<span class="${fireStr ? 'fire' : ''}">${rate}%${fireStr}</span>`;
    const b = doc.getElementById('pipBang');
    if (b) b.textContent = bangText;
    const t = doc.getElementById('pipTime');
    if (t) t.textContent = timeStr;
  }

  // Update fallback floating window
  const fbSide = document.getElementById('pipSide');
  if (fbSide) {
    fbSide.textContent = sideText;
    fbSide.className = 'pip-side ' + sideClass;
  }
  const fbMeta = document.getElementById('pipMeta');
  if (fbMeta) fbMeta.textContent = metaText;
  const fbConf = document.getElementById('pipConf');
  if (fbConf) fbConf.innerHTML = `<span class="${fireStr ? 'fire' : ''}">${rate}%${fireStr}</span>`;
  const fbBang = document.getElementById('pipBang');
  if (fbBang) fbBang.textContent = bangText;
}

document.getElementById('pipFAB').addEventListener('click', togglePip);

/* Drag fallback window */
(function initDragPip() {
  const win = document.getElementById('pipWin');
  const head = document.getElementById('pipHead');
  let dragging = false, sx = 0, sy = 0, ox = 0, oy = 0;

  function start(e) {
    if (e.target.classList.contains('close')) return;
    dragging = true;
    const r = win.getBoundingClientRect();
    sx = (e.touches ? e.touches[0].clientX : e.clientX);
    sy = (e.touches ? e.touches[0].clientY : e.clientY);
    ox = r.left; oy = r.top;
    win.style.transition = 'none';
    e.preventDefault();
  }
  function move(e) {
    if (!dragging) return;
    const cx = (e.touches ? e.touches[0].clientX : e.clientX);
    const cy = (e.touches ? e.touches[0].clientY : e.clientY);
    let nx = ox + (cx - sx);
    let ny = oy + (cy - sy);
    nx = Math.max(0, Math.min(window.innerWidth - win.offsetWidth, nx));
    ny = Math.max(0, Math.min(window.innerHeight - win.offsetHeight, ny));
    win.style.left = nx + 'px';
    win.style.top = ny + 'px';
    win.style.right = 'auto';
    win.style.bottom = 'auto';
  }
  function end() {
    dragging = false;
    win.style.transition = '';
  }

  head.addEventListener('mousedown', start);
  document.addEventListener('mousemove', move);
  document.addEventListener('mouseup', end);
  head.addEventListener('touchstart', start, {passive: false});
  document.addEventListener('touchmove', move, {passive: false});
  document.addEventListener('touchend', end);
})();

fetchData();
setInterval(fetchData, 1000);
</script>
</body>
</html>
"""


# ═══════════════════════════════════════════════════════
# GET ROUTES
# ═══════════════════════════════════════════════════════
@app.route("/", methods=["GET"])
def home():
    return render_template_string(HTML_TEMPLATE)


@app.route("/api/status", methods=["GET"])
def index():
    return _json_resp({
        "status": "online",
        "game": "LC79",
        "algorithm": "JOYBOY36 + FAST-DECAY 12 (unified)",
        "routes": {
            "hu": ["/api/hu", "/api/hu/thongke", "/api/hu/history"],
            "md5": ["/api/md5", "/api/md5/thongke", "/api/md5/history"],
        },
    })


@app.route("/api/hu", methods=["GET"])
def get_hu():
    rows = _fetch("hu", force=(request.args.get("force") == "1"))
    if not rows:
        return _json_resp({"success": False, "error": "Không lấy được dữ liệu Hũ LC79"}, status=502)
    return _json_resp(_build_predict(rows))


@app.route("/api/hu/thongke", methods=["GET"])
def get_hu_thongke():
    rows = _fetch("hu", force=(request.args.get("force") == "1"))
    if not rows:
        return _json_resp({"success": False, "error": "Không lấy được dữ liệu Hũ LC79"}, status=502)
    pred_now = _build_predict(rows)
    return _json_resp(_build_thongke(rows, pred_now))


@app.route("/api/hu/history", methods=["GET"])
def get_hu_history():
    rows = _fetch("hu", force=(request.args.get("force") == "1"))
    if not rows:
        return _json_resp({"success": False, "error": "Không lấy được dữ liệu Hũ LC79"}, status=502)
    return _json_resp(_build_history(rows, request.args.get("limit")))


@app.route("/api/md5", methods=["GET"])
def get_md5():
    rows = _fetch("md5", force=(request.args.get("force") == "1"))
    if not rows:
        return _json_resp({"success": False, "error": "Không lấy được dữ liệu MD5 LC79"}, status=502)
    return _json_resp(_build_predict(rows))


@app.route("/api/md5/thongke", methods=["GET"])
def get_md5_thongke():
    rows = _fetch("md5", force=(request.args.get("force") == "1"))
    if not rows:
        return _json_resp({"success": False, "error": "Không lấy được dữ liệu MD5 LC79"}, status=502)
    pred_now = _build_predict(rows)
    return _json_resp(_build_thongke(rows, pred_now))


@app.route("/api/md5/history", methods=["GET"])
def get_md5_history():
    rows = _fetch("md5", force=(request.args.get("force") == "1"))
    if not rows:
        return _json_resp({"success": False, "error": "Không lấy được dữ liệu MD5 LC79"}, status=502)
    return _json_resp(_build_history(rows, request.args.get("limit")))


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=False)
