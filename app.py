# -*- coding: utf-8 -*-
"""
LC79 API (Hũ + MD5) — 12-Algo Fast-Decay Precision (Render Ready v4)
GET routes:
  - GET /                : giao diện web + trạng thái route (hoặc ?format=json)
  - GET /api/hu          : dự đoán Hũ (bàn thường LC79)
  - GET /api/hu/history  : lịch sử phiên gốc Hũ
  - GET /api/hu/thongke  : thống kê dự đoán từng phiên Hũ
  - GET /api/md5         : dự đoán MD5 (bàn MD5 LC79)
  - GET /api/md5/history : lịch sử phiên gốc MD5
  - GET /api/md5/thongke : thống kê dự đoán từng phiên MD5
"""

import json
import logging
import os
import re
import threading
import time
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import requests
from flask import Flask, Response, request

# ═══════════════════════════════════════════════════════
# CẤU HÌNH UPSTREAM LC79 (BÓC TÁCH TỪ NGUỒN GỐC -> RENDER)
# ═══════════════════════════════════════════════════════
SOURCE_API_HU = [
    u.strip()
    for u in os.environ.get(
        "LC79_HU_UPSTREAM",
        os.environ.get(
            "LC79_UPSTREAM",
            "https://wtx.tele68.com/v1/tx/lite-sessions?cp=R&cl=R&pf=web&at=897ccdd1391cdbb50091fe7cd3283dd7",
        ),
    ).split(",")
    if u.strip()
]
SOURCE_API_MD5 = [
    u.strip()
    for u in os.environ.get(
        "LC79_MD5_UPSTREAM",
        "https://wtxmd52.tele68.com/v1/txmd5/sessions?cp=R&cl=R&pf=web&at=897ccdd1391cdbb50091fe7cd3283dd7",
    ).split(",")
    if u.strip()
]

TARGET_SESSIONS = max(20, min(int(os.environ.get("TX_TARGET_SESSIONS", "400")), 2000))
CACHE_TTL = float(os.environ.get("TX_CACHE_TTL", "4"))
HTTP_TIMEOUT = float(os.environ.get("TX_HTTP_TIMEOUT", "20"))
HTTP_RETRIES = int(os.environ.get("TX_HTTP_RETRIES", "2"))
REVERSE_MODE = os.environ.get("REVERSE_MODE", "0").strip().lower() in ("1", "true", "yes", "on")
ENABLE_BG_WORKER = os.environ.get("ENABLE_BG_WORKER", "1").strip().lower() in ("1", "true", "yes", "on")
BG_INTERVAL = max(1.0, float(os.environ.get("BG_INTERVAL", "2.0")))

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
log = logging.getLogger("lc79-fda12-render")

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
# THUẬT TOÁN 12-ALGO FAST-DECAY PRECISION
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
    """Trả (pred 'T'/'X'/None, confidence 0..99.0)."""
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
# BÓC TÁCH TỪ API GỐC LC79 -> CACHE TRÊN RAM CHO RENDER
# ═══════════════════════════════════════════════════════
_cache: Dict[str, Dict[str, Any]] = {
    "hu": {
        "rows": None,
        "ts": 0.0,
        "api_idx": 0,
        "error": None,
        "updated_at": None,
    },
    "md5": {
        "rows": None,
        "ts": 0.0,
        "api_idx": 0,
        "error": None,
        "updated_at": None,
    },
}
_cache_lock = threading.Lock()
_http = requests.Session()
_worker_started = False

BROWSER_HEADERS = {
    "User-Agent": "Mozilla/5.0 (Linux; Android 10; K) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Mobile Safari/537.36",
    "Accept": "application/json, text/plain, */*",
    "Referer": "https://tele68.com/",
    "Origin": "https://tele68.com",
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


def _with_cache_buster(url: str) -> str:
    sep = "&" if "?" in url else "?"
    return f"{url}{sep}_t={int(time.time() * 1000)}"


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
                    dices = tmp
                    break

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


def _norm_channel(ch: Optional[str]) -> str:
    val = (ch or "hu").strip().lower()
    if val in ("md5", "bàn md5", "ban md5"):
        return "md5"
    return "hu"


def _fetch(channel: str = "hu", force: bool = False) -> Optional[List[Dict[str, Any]]]:
    ch = _norm_channel(channel)
    apis = SOURCE_API_HU if ch == "hu" else SOURCE_API_MD5
    now = time.time()

    with _cache_lock:
        slot = _cache[ch]
        if not force and slot["rows"] is not None and (now - slot["ts"]) < CACHE_TTL:
            return slot["rows"]
        start_idx = slot["api_idx"]
        fallback_rows = slot["rows"]

    if not apis:
        return fallback_rows

    last_err: Optional[str] = None
    for offset in range(len(apis)):
        idx = (start_idx + offset) % len(apis)
        base_url = apis[idx]
        for attempt in range(1, HTTP_RETRIES + 1):
            try:
                resp = _http.get(_with_cache_buster(base_url), headers=BROWSER_HEADERS, timeout=HTTP_TIMEOUT)
                resp.raise_for_status()
                rows = _extract_rows(resp.json())
                if rows:
                    if len(rows) > TARGET_SESSIONS:
                        rows = rows[-TARGET_SESSIONS:]
                    with _cache_lock:
                        slot = _cache[ch]
                        slot["rows"] = rows
                        slot["ts"] = time.time()
                        slot["api_idx"] = idx
                        slot["error"] = None
                        slot["updated_at"] = datetime.now().strftime("%H:%M:%S • %d/%m/%Y")
                    return rows
                last_err = "Upstream LC79 trả về dữ liệu rỗng"
            except Exception as exc:
                last_err = f"{type(exc).__name__}"
                log.warning("[lc79:%s] url#%d attempt %d failed: %s", ch, idx, attempt, last_err)
                if attempt < HTTP_RETRIES:
                    time.sleep(0.4 * attempt)

    with _cache_lock:
        _cache[ch]["error"] = last_err or "Không lấy được dữ liệu upstream LC79"
        return _cache[ch]["rows"]


def _realtime_worker() -> None:
    while True:
        try:
            _fetch("hu", force=False)
            _fetch("md5", force=False)
        except Exception as exc:
            log.debug("background worker error: %s", exc)
        time.sleep(BG_INTERVAL)


def _ensure_worker() -> None:
    global _worker_started
    if not ENABLE_BG_WORKER or _worker_started:
        return
    with _cache_lock:
        if not _worker_started:
            t = threading.Thread(target=_realtime_worker, daemon=True)
            t.start()
            _worker_started = True


# ═══════════════════════════════════════════════════════
# BUILD JSON CHO LC79 (GIỮ CHUẨN /api/hu & /api/md5)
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
# GIAO DIỆN WEB & GET ROUTES (/api/hu & /api/md5)
# ═══════════════════════════════════════════════════════
HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="vi">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>LC79 FDA-12 • Render API</title>
<style>
*{box-sizing:border-box;margin:0;padding:0;font-family:ui-monospace,SFMono-Regular,Menlo,Consolas,monospace;}
body{background:#0f1115;color:#f3f4f6;padding:18px 14px 44px;display:flex;justify-content:center;}
.wrap{width:100%;max-width:560px;}
.top{display:flex;justify-content:space-between;align-items:center;gap:8px;margin-bottom:14px;flex-wrap:wrap;}
.badge{background:#dc2626;color:#fff;padding:4px 10px;border-radius:6px;font-size:11px;font-weight:700;letter-spacing:.6px;}
.sub{font-size:12px;color:#9ca3af;}
.tabs{display:grid;grid-template-columns:1fr 1fr;gap:8px;margin-bottom:14px;}
.tab{background:#181b22;border:1px solid #2a2f3a;color:#d1d5db;padding:10px;border-radius:8px;font-weight:700;font-size:13px;cursor:pointer;}
.tab.active{background:#dc2626;border-color:#ef4444;color:#fff;}
.card{background:#161920;border:1px solid #262b36;border-radius:12px;padding:16px;margin-bottom:14px;}
.pred-box{text-align:center;padding:10px 6px;border-bottom:1px solid #242934;margin-bottom:14px;}
.pred-label{font-size:11px;color:#9ca3af;text-transform:uppercase;letter-spacing:1px;}
.pred-val{font-size:44px;font-weight:900;margin:6px 0;line-height:1.1;}
.pred-val.tai{color:#f87171;}
.pred-val.xiu{color:#60a5fa;}
.conf{font-size:13px;color:#fbbf24;font-weight:700;}
.grid{display:grid;grid-template-columns:repeat(2,1fr);gap:8px;margin-bottom:14px;}
.cell{background:#101319;border:1px solid #222732;border-radius:8px;padding:10px;}
.cell .k{font-size:10px;color:#9ca3af;text-transform:uppercase;}
.cell .v{font-size:14px;font-weight:700;margin-top:3px;}
.cau{display:flex;flex-wrap:wrap;gap:4px;margin-top:8px;}
.c-pill{width:24px;height:24px;border-radius:5px;display:flex;align-items:center;justify-content:center;font-size:11px;font-weight:800;}
.c-pill.t{background:rgba(248,113,113,.18);color:#f87171;border:1px solid rgba(248,113,113,.4);}
.c-pill.x{background:rgba(96,165,250,.18);color:#60a5fa;border:1px solid rgba(96,165,250,.4);}
.routes{font-size:12px;line-height:1.7;color:#d1d5db;}
code{background:#101319;padding:2px 6px;border-radius:4px;color:#fca5a5;}
.btn{background:#232834;color:#fff;border:1px solid #374151;padding:8px 12px;border-radius:8px;font-size:12px;font-weight:700;cursor:pointer;}
.btn:hover{background:#2d3444;}
</style>
</head>
<body>
<div class="wrap">
  <div class="top">
    <div>
      <span class="badge">LC79 • 12-ALGO FAST-DECAY</span>
      <span class="sub" id="statusTxt">Đang đồng bộ...</span>
    </div>
    <button class="btn" onclick="loadAll(true)">↻ Làm mới</button>
  </div>

  <div class="tabs">
    <button class="tab active" id="tab-hu" onclick="setChannel('hu')">🎲 HŨ (LC79)</button>
    <button class="tab" id="tab-md5" onclick="setChannel('md5')">🔐 MD5 (LC79)</button>
  </div>

  <div class="card">
    <div class="pred-box">
      <div class="pred-label">Dự đoán phiên tiếp theo (<span id="nextPhien">--</span>)</div>
      <div class="pred-val" id="predSide">--</div>
      <div class="conf">Độ tin cậy: <span id="predConf">0%</span></div>
    </div>

    <div class="grid">
      <div class="cell"><div class="k">Phiên gần nhất</div><div class="v" id="lastPhien">--</div></div>
      <div class="cell"><div class="k">Kết quả</div><div class="v" id="lastRes">--</div></div>
      <div class="cell"><div class="k">Xúc xắc / Tổng</div><div class="v" id="diceSum">--</div></div>
      <div class="cell"><div class="k">Thống kê (Đúng/Sai)</div><div class="v" id="statSummary">--</div></div>
    </div>

    <div>
      <div class="k" style="font-size:11px;color:#9ca3af;">Cầu gần đây</div>
      <div class="cau" id="cauBox"></div>
    </div>
  </div>

  <div class="card routes">
    <div style="font-weight:700;margin-bottom:6px;">GET Endpoints</div>
    <div>• <code>GET /api/hu</code> · <code>GET /api/hu/history</code> · <code>GET /api/hu/thongke</code></div>
    <div>• <code>GET /api/md5</code> · <code>GET /api/md5/history</code> · <code>GET /api/md5/thongke</code></div>
  </div>
</div>

<script>
let channel = 'hu';

function setChannel(ch) {
  channel = ch;
  document.getElementById('tab-hu').classList.toggle('active', ch === 'hu');
  document.getElementById('tab-md5').classList.toggle('active', ch === 'md5');
  loadAll(false);
}

async function loadAll(force) {
  const q = force ? '?force=1' : '';
  const base = channel === 'hu' ? '/api/hu' : '/api/md5';
  try {
    const [pRes, sRes] = await Promise.all([
      fetch(`${base}${q}`),
      fetch(`${base}/thongke${q}`)
    ]);
    const p = await pRes.json();
    const s = await sRes.json();
    if (!pRes.ok || p.success === false) {
      document.getElementById('statusTxt').textContent = p.error || 'Lỗi lấy dữ liệu LC79';
      return;
    }
    document.getElementById('statusTxt').textContent = 'LC79 Online • Render Ready';
    document.getElementById('nextPhien').textContent = p['phien du doan'] ?? '--';

    const elSide = document.getElementById('predSide');
    const isTai = p.du_doan === 'TAI';
    elSide.textContent = isTai ? 'TÀI' : 'XỈU';
    elSide.className = 'pred-val ' + (isTai ? 'tai' : 'xiu');

    document.getElementById('predConf').textContent = (p.ti_le ?? 0) + '%';
    document.getElementById('lastPhien').textContent = '#' + (p.phien ?? '--');
    document.getElementById('lastRes').textContent = p.ket_qua ?? '--';
    document.getElementById('diceSum').textContent = `${p.chi_tiet || '--'} (Tổng ${p.tong ?? '--'})`;

    if (s && typeof s.dung === 'number') {
      document.getElementById('statSummary').textContent = `${s.dung}/${s.sai} (${s.ty_le_dung ?? 0}%)`;
    } else {
      document.getElementById('statSummary').textContent = '--';
    }

    const cau = (p.cau || '').split('').map(c =>
      `<span class="c-pill ${c === 'T' ? 't' : 'x'}">${c}</span>`
    ).join('');
    document.getElementById('cauBox').innerHTML = cau;
  } catch (e) {
    document.getElementById('statusTxt').textContent = 'Mất kết nối API LC79';
  }
}

loadAll(false);
setInterval(() => loadAll(false), 3000);
</script>
</body>
</html>
"""


@app.route("/", methods=["GET"])
def index():
    _ensure_worker()
    if request.args.get("format") == "json":
        return _json_resp({
            "status": "online",
            "game": "LC79",
            "algorithm": "12-Algo Fast-Decay Precision",
            "routes": {
                "hu": ["/api/hu", "/api/hu/history", "/api/hu/thongke"],
                "md5": ["/api/md5", "/api/md5/history", "/api/md5/thongke"],
            },
        })
    return Response(HTML_TEMPLATE, status=200, mimetype="text/html; charset=utf-8")


@app.route("/api/hu", methods=["GET"])
def get_hu():
    _ensure_worker()
    rows = _fetch("hu", force=(request.args.get("force") == "1"))
    if not rows:
        return _json_resp({"success": False, "error": "Không lấy được dữ liệu Hũ LC79"}, status=502)
    return _json_resp(_build_predict(rows))


@app.route("/api/hu/history", methods=["GET"])
def get_hu_history():
    _ensure_worker()
    rows = _fetch("hu", force=(request.args.get("force") == "1"))
    if not rows:
        return _json_resp({"success": False, "error": "Không lấy được dữ liệu Hũ LC79"}, status=502)
    return _json_resp(_build_history(rows, request.args.get("limit")))


@app.route("/api/hu/thongke", methods=["GET"])
def get_hu_thongke():
    _ensure_worker()
    rows = _fetch("hu", force=(request.args.get("force") == "1"))
    if not rows:
        return _json_resp({"success": False, "error": "Không lấy được dữ liệu Hũ LC79"}, status=502)
    pred_now = _build_predict(rows)
    return _json_resp(_build_thongke(rows, pred_now))


@app.route("/api/md5", methods=["GET"])
def get_md5():
    _ensure_worker()
    rows = _fetch("md5", force=(request.args.get("force") == "1"))
    if not rows:
        return _json_resp({"success": False, "error": "Không lấy được dữ liệu MD5 LC79"}, status=502)
    return _json_resp(_build_predict(rows))


@app.route("/api/md5/history", methods=["GET"])
def get_md5_history():
    _ensure_worker()
    rows = _fetch("md5", force=(request.args.get("force") == "1"))
    if not rows:
        return _json_resp({"success": False, "error": "Không lấy được dữ liệu MD5 LC79"}, status=502)
    return _json_resp(_build_history(rows, request.args.get("limit")))


@app.route("/api/md5/thongke", methods=["GET"])
def get_md5_thongke():
    _ensure_worker()
    rows = _fetch("md5", force=(request.args.get("force") == "1"))
    if not rows:
        return _json_resp({"success": False, "error": "Không lấy được dữ liệu MD5 LC79"}, status=502)
    pred_now = _build_predict(rows)
    return _json_resp(_build_thongke(rows, pred_now))


if __name__ == "__main__":
    _ensure_worker()
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=False, threaded=True)
