# -*- coding: utf-8 -*-
"""
HitClub Hũ + MD5 API — 12-Algo Fast-Decay Precision (từ c17.py)
GET routes:
  - GET /                : trạng thái & danh sách route (ẩn upstream)
  - GET /api/hu          : dự đoán Hũ
  - GET /api/hu/thongke  : thống kê đúng/sai Hũ
  - GET /api/hu/history  : lịch sử phiên Hũ
  - GET /api/md5         : dự đoán MD5
  - GET /api/md5/thongke : thống kê đúng/sai MD5
  - GET /api/md5/history : lịch sử phiên MD5
"""

import json
import logging
import os
import re
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import requests
from flask import Flask, Response, request

# ═══════════════════════════════════════════════════════
# CẤU HÌNH UPSTREAM & SERVER
# ═══════════════════════════════════════════════════════
HU_UPSTREAM = os.environ.get(
    "HITCLUB_HU_UPSTREAM",
    "https://apihitclubhihi.onrender.com/api/hitclub/hu",
)
MD5_UPSTREAM = os.environ.get(
    "HITCLUB_MD5_UPSTREAM",
    "https://apihitclubhihi.onrender.com/api/hitclub/md5",
)
TARGET_SESSIONS = max(20, min(int(os.environ.get("TX_TARGET_SESSIONS", "400")), 2000))
CACHE_TTL = float(os.environ.get("TX_CACHE_TTL", "4"))
HTTP_TIMEOUT = float(os.environ.get("TX_HTTP_TIMEOUT", "20"))
HTTP_RETRIES = int(os.environ.get("TX_HTTP_RETRIES", "2"))
REVERSE_MODE = os.environ.get("REVERSE_MODE", "0").strip() in ("1", "true", "True")

FDA = {
    "half_life": 8,
    "lambda": 0.5 ** (1.0 / 8),
    "min_hist": 20,
    "threshold": 0.0,
    "prec_weight": 0.5,
}

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
log = logging.getLogger("hitclub-fda12")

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
# THUẬT TOÁN 12-ALGO FAST-DECAY PRECISION (từ c17.py)
# ═══════════════════════════════════════════════════════
def _to_bits(hist: List[str]) -> List[int]:
    return [1 if c == "T" else 0 for c in hist]


def _ema_fast_decay(bits: List[int], half_life: float) -> List[float]:
    lam = 0.5 ** (1.0 / half_life)
    out: List[float] = []
    e = float(bits[0])
    for x in bits:
        e = lam * e + (1.0 - lam) * x
        out.append(e)
    return out


def algo_1_markov(hist: List[str]) -> int:
    if len(hist) < 5:
        return 0
    cur = 1 if hist[-1] == "T" else 0
    trans = {0: [0, 0], 1: [0, 0]}
    for i in range(1, len(hist)):
        p = 1 if hist[i - 1] == "T" else 0
        c = 1 if hist[i] == "T" else 0
        trans[p][c] += 1
    t = trans[cur]
    if sum(t) == 0:
        return 0
    return 1 if t[1] > t[0] else -1


def algo_2_ema(hist: List[str]) -> int:
    if len(hist) < 10:
        return 0
    bits = _to_bits(hist)
    fast = _ema_fast_decay(bits, 5)[-1]
    slow = _ema_fast_decay(bits, 15)[-1]
    return 1 if fast > slow else -1


def algo_3_rsi(hist: List[str], period: int = 14) -> int:
    if len(hist) < period + 1:
        return 0
    bits = _to_bits(hist)
    d = np.diff(np.array(bits[-(period + 1):], dtype=float))
    gain = float(np.mean(np.clip(d, 0, None)))
    loss = float(-np.mean(np.clip(d, None, 0)))
    if loss == 0:
        return 1 if gain > 0 else 0
    rsi = 100.0 - 100.0 / (1.0 + gain / loss)
    return 1 if rsi > 55 else (-1 if rsi < 45 else 0)


def algo_4_streak(hist: List[str]) -> int:
    if len(hist) < 3:
        return 0
    last = hist[-1]
    n = 0
    for v in reversed(hist):
        if v == last:
            n += 1
        else:
            break
    if n >= 3:
        return -1 if last == "T" else 1
    return 0


def algo_5_parity(hist: List[str]) -> int:
    if len(hist) < 6:
        return 0
    par = _to_bits(hist[-6:])
    return 1 if sum(par) >= 4 else (-1 if sum(par) <= 2 else 0)


def algo_6_slope(hist: List[str]) -> int:
    if len(hist) < 10:
        return 0
    bits = np.array(_to_bits(hist[-10:]), dtype=float)
    x = np.arange(len(bits), dtype=float)
    slope = float(np.polyfit(x, bits, 1)[0])
    return 1 if slope > 0.05 else (-1 if slope < -0.05 else 0)


def algo_7_volatility(hist: List[str]) -> int:
    if len(hist) < 10:
        return 0
    bits = _to_bits(hist[-10:])
    return 1 if float(np.std(bits)) > 0.45 else -1


def algo_8_mode(hist: List[str]) -> int:
    if len(hist) < 20:
        return 0
    vals, counts = np.unique(_to_bits(hist[-20:]), return_counts=True)
    mode = int(vals[int(np.argmax(counts))])
    return 1 if mode == 1 else -1


def algo_9_quantile(hist: List[str]) -> int:
    if len(hist) < 20:
        return 0
    bits = _to_bits(hist[-20:])
    cur = bits[-1]
    q = float(np.mean(np.array(bits) <= cur))
    return 1 if q > 0.6 else (-1 if q < 0.4 else 0)


def algo_10_momentum(hist: List[str]) -> int:
    if len(hist) < 6:
        return 0
    bits = _to_bits(hist)
    m = bits[-1] - bits[-6]
    return 1 if m > 0 else (-1 if m < 0 else 0)


def algo_11_ratio(hist: List[str]) -> int:
    if len(hist) < 12:
        return 0
    ratio = float(np.mean(_to_bits(hist[-12:])))
    return 1 if ratio < 0.4 else (-1 if ratio > 0.6 else 0)


def algo_12_ewma_precision(hist: List[str]) -> int:
    if len(hist) < 5:
        return 0
    bits = np.array(_to_bits(hist), dtype=float)
    n = len(bits)
    ages = np.arange(n - 1, -1, -1, dtype=float)
    w = FDA["lambda"] ** ages
    w /= w.sum()
    ewma = float(np.sum(bits * w))
    bias = float(np.sum((bits - ewma) * w))
    score = ewma + bias * 0.5
    return 1 if score >= 0.5 else -1


ALGO_12 = [
    algo_1_markov,
    algo_2_ema,
    algo_3_rsi,
    algo_4_streak,
    algo_5_parity,
    algo_6_slope,
    algo_7_volatility,
    algo_8_mode,
    algo_9_quantile,
    algo_10_momentum,
    algo_11_ratio,
    algo_12_ewma_precision,
]


def predict_fast_decay(hist: List[str]) -> Tuple[Optional[str], float]:
    """Trả (pred 'T'/'X'/None, confidence 0..1)."""
    min_h = min(FDA["min_hist"], max(6, len(hist)))
    if len(hist) < min_h:
        return (None, 0.0)

    votes = np.array([fn(hist) for fn in ALGO_12], dtype=float)
    ages = np.arange(len(votes) - 1, -1, -1, dtype=float)
    decay_w = FDA["lambda"] ** ages
    precision_w = np.abs(votes) + FDA["prec_weight"]
    w = decay_w * precision_w
    s = float(w.sum())
    if s == 0.0:
        return (None, 0.0)
    w /= s

    score = float(np.sum(votes * w))
    conf = (score + 1.0) / 2.0
    pred = "T" if score >= FDA["threshold"] else "X"

    if REVERSE_MODE:
        pred = "X" if pred == "T" else "T"

    return (pred, round(min(max(conf, 0.0), 0.99) * 100.0, 1))


# ═══════════════════════════════════════════════════════
# PARSE & FETCH UPSTREAM
# ═══════════════════════════════════════════════════════
_cache: Dict[str, Dict[str, Any]] = {
    "hu": {"rows": None, "ts": 0.0},
    "md5": {"rows": None, "ts": 0.0},
}

BROWSER_HEADERS = {
    "User-Agent": "Mozilla/5.0 (Linux; Android 10) AppleWebKit/537.36 Chrome/124.0.0.0 Mobile Safari/537.36",
    "Accept": "application/json, text/plain, */*",
}


def _norm_tx(v: Any) -> Optional[str]:
    if v is None:
        return None
    if isinstance(v, bool):
        return "T" if v else "X"
    if isinstance(v, (int, float)):
        if int(v) == 1:
            return "T"
        if int(v) == 0:
            return "X"
        return None
    s = str(v).strip().upper()
    s = s.replace("À", "A").replace("Ỉ", "I").replace("Ị", "I").replace("Ì", "I")
    if s in ("T", "TAI", "BIG", "1", "TRUE"):
        return "T"
    if s in ("X", "XIU", "SMALL", "0", "FALSE"):
        return "X"
    if "TAI" in s and "XIU" not in s:
        return "T"
    if "XIU" in s:
        return "X"
    return None


def _pick(d: Dict[str, Any], keys: Tuple[str, ...]) -> Any:
    low = {str(k).lower().replace("_", ""): v for k, v in d.items()}
    for k in keys:
        kl = k.lower().replace("_", "")
        if kl in low and low[kl] not in (None, "", []):
            return low[kl]
    return None


def _parse_phien(raw_id: Any, idx: int) -> Any:
    if raw_id is None:
        return idx + 1
    m = re.search(r"\d+", str(raw_id))
    if m:
        return int(m.group(0))
    return str(raw_id).strip() or (idx + 1)


def _extract_rows(payload: Any) -> List[Dict[str, Any]]:
    items: List[Dict[str, Any]] = []
    if isinstance(payload, list):
        items = [x for x in payload if isinstance(x, dict)]
    elif isinstance(payload, dict):
        for k in ("list", "data", "history", "items", "records", "sessions"):
            if isinstance(payload.get(k), list):
                items = [x for x in payload[k] if isinstance(x, dict)]
                break
        if not items:
            def _walk(o: Any):
                if isinstance(o, dict):
                    items.append(o)
                    for v in o.values():
                        _walk(v)
                elif isinstance(o, list):
                    for v in o:
                        _walk(v)
            _walk(payload)

    rows: List[Dict[str, Any]] = []
    for idx, it in enumerate(items):
        raw_res = _pick(it, ("ket_qua", "ketqua", "resultTruyenThong", "result", "kq", "tx", "taixiu"))
        tx = _norm_tx(raw_res)

        dices: List[int] = []
        raw_dice = _pick(it, ("xuc_xac", "xucxac", "dice", "dices", "xx"))
        if isinstance(raw_dice, (list, tuple)):
            for x in raw_dice[:3]:
                try:
                    iv = int(x)
                    if 1 <= iv <= 6:
                        dices.append(iv)
                except Exception:
                    pass
        if len(dices) < 3:
            vals = []
            for pfx in ("xuc_xac", "xucxac", "dice", "xx"):
                tmp = []
                for n in (1, 2, 3):
                    v = _pick(it, (f"{pfx}{n}", f"{pfx}_{n}"))
                    if v is not None:
                        try:
                            iv = int(v)
                            if 1 <= iv <= 6:
                                tmp.append(iv)
                        except Exception:
                            pass
                if len(tmp) == 3:
                    vals = tmp
                    break
            if vals:
                dices = vals

        raw_tot = _pick(it, ("tong", "total", "point", "diem", "sum"))
        tot: Optional[int] = None
        if raw_tot is not None:
            try:
                tot = int(float(raw_tot))
            except Exception:
                tot = None
        if tot is None and len(dices) == 3:
            tot = sum(dices)

        if tx is None and tot is not None:
            tx = "T" if tot >= 11 else "X"
        if tx not in ("T", "X"):
            continue

        pid = _parse_phien(
            _pick(it, ("phien", "id", "session", "sessionId", "session_id", "round", "issue")),
            idx,
        )
        d1 = dices[0] if len(dices) >= 1 else None
        d2 = dices[1] if len(dices) >= 2 else None
        d3 = dices[2] if len(dices) >= 3 else None
        chi_tiet = f"{d1}-{d2}-{d3}" if (d1 is not None and d2 is not None and d3 is not None) else ""
        ket_qua_label = "Tài" if tx == "T" else "Xỉu"
        thoi_gian = str(_pick(it, ("thoi_gian", "thoigian", "time", "created_at", "timestamp")) or "")

        rows.append({
            "phien": pid,
            "xuc_xac": dices,
            "xuc_xac1": d1,
            "xuc_xac2": d2,
            "xuc_xac3": d3,
            "tong": tot,
            "ket_qua": ket_qua_label,
            "thoi_gian": thoi_gian,
            "tx": tx,
            "chi_tiet": chi_tiet,
        })

    if rows and all(isinstance(r["phien"], int) for r in rows):
        rows.sort(key=lambda r: r["phien"])

    seen = set()
    uniq: List[Dict[str, Any]] = []
    for r in rows:
        k = str(r["phien"])
        if k in seen:
            continue
        seen.add(k)
        uniq.append(r)
    return uniq


def _fetch(channel: str, force: bool = False) -> Optional[List[Dict[str, Any]]]:
    url = HU_UPSTREAM if channel == "hu" else MD5_UPSTREAM
    slot = _cache[channel]
    now = time.time()

    if not force and slot["rows"] is not None and (now - slot["ts"]) < CACHE_TTL:
        return slot["rows"]

    if not url:
        return slot["rows"]

    for attempt in range(1, HTTP_RETRIES + 1):
        try:
            resp = requests.get(url, headers=BROWSER_HEADERS, timeout=HTTP_TIMEOUT)
            resp.raise_for_status()
            rows = _extract_rows(resp.json())
            if rows:
                if len(rows) > TARGET_SESSIONS:
                    rows = rows[-TARGET_SESSIONS:]
                slot["rows"] = rows
                slot["ts"] = now
                return rows
        except Exception as exc:
            log.warning("[%s] attempt %d failed: %s", channel, attempt, type(exc).__name__)
            if attempt < HTTP_RETRIES:
                time.sleep(0.5 * attempt)

    return slot["rows"]


# ═══════════════════════════════════════════════════════
# BUILD JSON THEO MẪU HITCLUB
# ═══════════════════════════════════════════════════════
def _next_phien(phien_val: Any) -> Any:
    if isinstance(phien_val, int):
        return phien_val + 1
    m = re.search(r"\d+", str(phien_val or ""))
    return (int(m.group(0)) + 1) if m else None


def _build_predict(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    last = rows[-1]
    seq = [r["tx"] for r in rows]
    pred_tx, ti_le = predict_fast_decay(seq)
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
        "cau": "".join(seq[-15:]),
    }


def _build_thongke(rows: List[Dict[str, Any]], pred_now: Dict[str, Any]) -> Dict[str, Any]:
    seq = [r["tx"] for r in rows]
    start_idx = max(1, min(FDA["min_hist"], len(seq) - 1))

    dung = 0
    sai = 0
    evals: List[Dict[str, Any]] = []

    for i in range(start_idx, len(seq)):
        sub = seq[:i]
        p_tx, conf = predict_fast_decay(sub)
        if p_tx is None:
            continue
        actual_tx = seq[i]
        ok = (p_tx == actual_tx)
        if ok:
            dung += 1
        else:
            sai += 1

        actual_label = "TAI" if actual_tx == "T" else "XIU"
        evals.append({
            "phien du doan": rows[i]["phien"],
            "du_doan": "TAI" if p_tx == "T" else "XIU",
            "ti_le": conf,
            "kết quả": f"{actual_label} {'✅️' if ok else '❌️'}",
        })

    danh_sach: List[Dict[str, Any]] = []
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
        "tong_phien": len(rows),
        "dung": dung,
        "sai": sai,
        "ty_le_dung": ty_le_dung,
        "danh_sach": danh_sach,
    }


def _build_history(rows: List[Dict[str, Any]], limit_raw: Optional[str] = None) -> List[Dict[str, Any]]:
    view = rows
    if limit_raw:
        try:
            view = rows[-max(1, int(limit_raw)):]
        except ValueError:
            pass

    return [
        {
            "phien": str(r["phien"]),
            "xuc_xac": r["xuc_xac"],
            "xuc_xac1": r["xuc_xac1"],
            "xuc_xac2": r["xuc_xac2"],
            "xuc_xac3": r["xuc_xac3"],
            "tong": r["tong"],
            "ket_qua": r["ket_qua"],
            "thoi_gian": r["thoi_gian"],
        }
        for r in reversed(view)
    ]


# ═══════════════════════════════════════════════════════
# GET ROUTES (HŨ & MD5)
# ═══════════════════════════════════════════════════════
@app.route("/", methods=["GET"])
def index():
    return _json_resp({
        "status": "online",
        "algorithm": "12-Algo Fast-Decay Precision",
        "routes": {
            "hu": ["/api/hu", "/api/hu/thongke", "/api/hu/history"],
            "md5": ["/api/md5", "/api/md5/thongke", "/api/md5/history"],
        },
    })


@app.route("/api/hu", methods=["GET"])
def get_hu():
    rows = _fetch("hu", force=(request.args.get("force") == "1"))
    if not rows:
        return _json_resp({"success": False, "error": "Không lấy được dữ liệu Hũ"}, status=502)
    return _json_resp(_build_predict(rows))


@app.route("/api/hu/thongke", methods=["GET"])
def get_hu_thongke():
    rows = _fetch("hu", force=(request.args.get("force") == "1"))
    if not rows:
        return _json_resp({"success": False, "error": "Không lấy được dữ liệu Hũ"}, status=502)
    pred_now = _build_predict(rows)
    return _json_resp(_build_thongke(rows, pred_now))


@app.route("/api/hu/history", methods=["GET"])
def get_hu_history():
    rows = _fetch("hu", force=(request.args.get("force") == "1"))
    if not rows:
        return _json_resp({"success": False, "error": "Không lấy được dữ liệu Hũ"}, status=502)
    return _json_resp(_build_history(rows, request.args.get("limit")))


@app.route("/api/md5", methods=["GET"])
def get_md5():
    rows = _fetch("md5", force=(request.args.get("force") == "1"))
    if not rows:
        return _json_resp({"success": False, "error": "Không lấy được dữ liệu MD5"}, status=502)
    return _json_resp(_build_predict(rows))


@app.route("/api/md5/thongke", methods=["GET"])
def get_md5_thongke():
    rows = _fetch("md5", force=(request.args.get("force") == "1"))
    if not rows:
        return _json_resp({"success": False, "error": "Không lấy được dữ liệu MD5"}, status=502)
    pred_now = _build_predict(rows)
    return _json_resp(_build_thongke(rows, pred_now))


@app.route("/api/md5/history", methods=["GET"])
def get_md5_history():
    rows = _fetch("md5", force=(request.args.get("force") == "1"))
    if not rows:
        return _json_resp({"success": False, "error": "Không lấy được dữ liệu MD5"}, status=502)
    return _json_resp(_build_history(rows, request.args.get("limit")))


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=False)
