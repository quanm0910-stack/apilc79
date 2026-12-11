# -*- coding: utf-8 -*-
"""
LC79 Hũ + MD5 API & Giao diện Studio v4.0
Thuật toán: 12-Algo Fast-Decay Precision
"""

import json
import logging
import os
import re
import time
import threading
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import requests
from flask import Flask, Response, render_template_string, request

# ═══════════════════════════════════════════════════════
# CẤU HÌNH UPSTREAM & SERVER (LC79)
# ═══════════════════════════════════════════════════════
LC79_HU_UPSTREAM = os.environ.get(
    "LC79_HU_UPSTREAM",
    "https://wtx.tele68.com/v1/tx/sessions",
).strip()
LC79_MD5_UPSTREAM = os.environ.get(
    "LC79_MD5_UPSTREAM",
    "https://wtxmd52.tele68.com/v1/txmd5/lite-sessions",
).strip()
CREDIT = os.environ.get("API_CREDIT", "@Joyboy36vn")
TARGET_SESSIONS = max(20, min(int(os.environ.get("TX_TARGET_SESSIONS", "1000")), 3000))
CACHE_TTL = float(os.environ.get("TX_CACHE_TTL", "1.5"))
HTTP_TIMEOUT = float(os.environ.get("TX_HTTP_TIMEOUT", "15"))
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
log = logging.getLogger("lc79-fda12-ui")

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


@app.route("/manifest.json", methods=["GET"])
def manifest():
    return _json_resp({
        "name": "Tài Xỉu AI • LC79",
        "short_name": "LC79 AI",
        "start_url": "/",
        "display": "standalone",
        "background_color": "#07090f",
        "theme_color": "#07090f",
        "icons": [{
            "src": "data:image/svg+xml,<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 100 100'><text y='.9em' font-size='90'>⚡</text></svg>",
            "sizes": "192x192",
            "type": "image/svg+xml",
        }],
    })


@app.route("/sw.js", methods=["GET"])
def sw():
    return Response("self.addEventListener('fetch', function(e) {});", mimetype="application/javascript")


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
    if len(hist) < 2:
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
    if len(hist) < 3:
        return 0
    bits = _to_bits(hist)
    fast = _ema_fast_decay(bits, 5)[-1]
    slow = _ema_fast_decay(bits, 15)[-1]
    return 1 if fast > slow else -1


def algo_3_rsi(hist: List[str], period: int = 14) -> int:
    if len(hist) < 3:
        return 0
    w = min(period, len(hist) - 1)
    bits = _to_bits(hist)
    d = np.diff(np.array(bits[-(w + 1):], dtype=float))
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
    if len(hist) < 4:
        return 0
    sub = _to_bits(hist[-6:])
    half = len(sub) / 2.0
    if sum(sub) > half + 0.5:
        return 1
    if sum(sub) < half - 0.5:
        return -1
    return 0


def algo_6_slope(hist: List[str]) -> int:
    if len(hist) < 4:
        return 0
    bits = np.array(_to_bits(hist[-10:]), dtype=float)
    x = np.arange(len(bits), dtype=float)
    slope = float(np.polyfit(x, bits, 1)[0])
    return 1 if slope > 0.05 else (-1 if slope < -0.05 else 0)


def algo_7_volatility(hist: List[str]) -> int:
    if len(hist) < 4:
        return 0
    bits = _to_bits(hist[-10:])
    return 1 if float(np.std(bits)) > 0.45 else -1


def algo_8_mode(hist: List[str]) -> int:
    if len(hist) < 3:
        return 0
    vals, counts = np.unique(_to_bits(hist[-20:]), return_counts=True)
    mode = int(vals[int(np.argmax(counts))])
    return 1 if mode == 1 else -1


def algo_9_quantile(hist: List[str]) -> int:
    if len(hist) < 4:
        return 0
    bits = _to_bits(hist[-20:])
    cur = bits[-1]
    q = float(np.mean(np.array(bits) <= cur))
    return 1 if q > 0.6 else (-1 if q < 0.4 else 0)


def algo_10_momentum(hist: List[str]) -> int:
    if len(hist) < 4:
        return 0
    bits = _to_bits(hist)
    idx = max(0, len(bits) - 6)
    m = bits[-1] - bits[idx]
    return 1 if m > 0 else (-1 if m < 0 else 0)


def algo_11_ratio(hist: List[str]) -> int:
    if len(hist) < 4:
        return 0
    ratio = float(np.mean(_to_bits(hist[-12:])))
    return 1 if ratio < 0.4 else (-1 if ratio > 0.6 else 0)


def algo_12_ewma_precision(hist: List[str]) -> int:
    if len(hist) < 2:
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
    ("Markov Bậc 1", algo_1_markov),
    ("EMA Nhanh/Chậm", algo_2_ema),
    ("RSI 14", algo_3_rsi),
    ("Bẻ Bệt (Streak)", algo_4_streak),
    ("Chẵn Lẻ 6 Phiên", algo_5_parity),
    ("Độ Dốc (Slope)", algo_6_slope),
    ("Biến Động (Std)", algo_7_volatility),
    ("Mode 20 Phiên", algo_8_mode),
    ("Phân Vị (Quantile)", algo_9_quantile),
    ("Động Lượng (Momentum)", algo_10_momentum),
    ("Tỷ Lệ Đảo (Ratio)", algo_11_ratio),
    ("EWMA Precision", algo_12_ewma_precision),
]


def predict_fast_decay(
    hist: List[str],
    min_required: Optional[int] = None,
) -> Tuple[Optional[str], float, List[Dict[str, Any]]]:
    req = 1 if min_required is None else min_required
    if len(hist) < req:
        return (None, 0.0, [])

    votes = np.array([fn(hist) for _, fn in ALGO_12], dtype=float)
    ages = np.arange(len(votes) - 1, -1, -1, dtype=float)
    decay_w = FDA["lambda"] ** ages
    precision_w = np.abs(votes) + FDA["prec_weight"]
    w = decay_w * precision_w
    s = float(w.sum())
    if s == 0.0:
        return (None, 0.0, [])
    w /= s

    score = float(np.sum(votes * w))
    conf = (score + 1.0) / 2.0
    pred = "T" if score >= FDA["threshold"] else "X"

    if REVERSE_MODE:
        pred = "X" if pred == "T" else "T"

    details: List[Dict[str, Any]] = []
    for idx, (name, _) in enumerate(ALGO_12):
        v = int(votes[idx])
        details.append({
            "name": name,
            "vote": "TÀI" if v > 0 else ("XỈU" if v < 0 else "HÒA"),
            "weight": round(float(w[idx]) * 100.0, 2),
        })

    return (pred, round(min(max(conf, 0.0), 0.99) * 100.0, 1), details)


# ═══════════════════════════════════════════════════════
# PARSE, MERGE LỊCH SỬ TÍCH LŨY & FETCH UPSTREAM
# ═══════════════════════════════════════════════════════
_cache: Dict[str, Dict[str, Any]] = {
    "hu": {"rows": [], "by_id": {}, "ts": 0.0, "error": None},
    "md5": {"rows": [], "by_id": {}, "ts": 0.0, "error": None},
}
_cache_lock = threading.RLock()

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
    s = (
        s.replace("À", "A")
        .replace("Á", "A")
        .replace("Ả", "A")
        .replace("Ã", "A")
        .replace("Ạ", "A")
        .replace("Ỉ", "I")
        .replace("Ị", "I")
        .replace("Ì", "I")
        .replace("Í", "I")
        .replace("Ĩ", "I")
    )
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
        raw_res = _pick(it, ("ket_qua", "ketqua", "resultTruyenThong", "result", "kq", "tx", "taixiu", "side"))
        tx = _norm_tx(raw_res)

        dices: List[int] = []
        raw_dice = _pick(it, ("xuc_xac", "xucxac", "dice", "dices", "xx", "dices_result"))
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
            for pfx in ("xuc_xac", "xucxac", "dice", "dices", "xx"):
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

        raw_tot = _pick(it, ("tong", "total", "point", "diem", "sum", "score"))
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
            _pick(it, ("phien", "id", "session", "sessionId", "session_id", "round", "issue", "ky")),
            idx,
        )
        d1 = dices[0] if len(dices) >= 1 else None
        d2 = dices[1] if len(dices) >= 2 else None
        d3 = dices[2] if len(dices) >= 3 else None
        chi_tiet = f"{d1}-{d2}-{d3}" if (d1 is not None and d2 is not None and d3 is not None) else ""
        ket_qua_label = "Tài" if tx == "T" else "Xỉu"
        thoi_gian = str(_pick(it, ("thoi_gian", "thoigian", "time", "created_at", "timestamp", "date")) or "")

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
    url = LC79_HU_UPSTREAM if channel == "hu" else LC79_MD5_UPSTREAM
    with _cache_lock:
        slot = _cache[channel]
        now = time.time()
        if not force and slot["rows"] and (now - slot["ts"]) < CACHE_TTL:
            return list(slot["rows"])
        existing_rows = list(slot["rows"])
        existing_by_id = dict(slot["by_id"])

    if not url:
        with _cache_lock:
            slot["error"] = "Chưa cấu hình URL upstream"
        return existing_rows or None

    for attempt in range(1, HTTP_RETRIES + 1):
        try:
            sep = "&" if "?" in url else "?"
            req_url = f"{url}{sep}_t={int(time.time() * 1000)}"
            resp = requests.get(req_url, headers=BROWSER_HEADERS, timeout=HTTP_TIMEOUT)
            resp.raise_for_status()
            fresh_rows = _extract_rows(resp.json())
            if fresh_rows:
                by_id: Dict[str, Dict[str, Any]] = existing_by_id
                for r in fresh_rows:
                    by_id[str(r["phien"])] = r

                merged = list(by_id.values())
                if all(isinstance(r["phien"], int) for r in merged):
                    merged.sort(key=lambda r: r["phien"])

                if len(merged) > TARGET_SESSIONS:
                    merged = merged[-TARGET_SESSIONS:]
                    by_id = {str(r["phien"]): r for r in merged}

                with _cache_lock:
                    slot["by_id"] = by_id
                    slot["rows"] = merged
                    slot["ts"] = time.time()
                    slot["error"] = None
                return list(merged)
        except Exception as exc:
            log.warning("[lc79:%s] attempt %d failed: %s", channel, attempt, type(exc).__name__)
            if attempt < HTTP_RETRIES:
                time.sleep(0.35 * attempt)

    with _cache_lock:
        if existing_rows:
            slot["error"] = "Đang dùng dữ liệu cache tạm thời"
        else:
            slot["error"] = f"Không lấy được dữ liệu LC79 {channel.upper()}"
    return existing_rows or None


# ═══════════════════════════════════════════════════════
# BUILD JSON (TƯƠNG THÍCH CẢ SCHEMA MỚI & CŨ)
# ═══════════════════════════════════════════════════════
def _next_phien(phien_val: Any) -> Any:
    if isinstance(phien_val, int):
        return phien_val + 1
    m = re.search(r"\d+", str(phien_val or ""))
    return (int(m.group(0)) + 1) if m else None


def _build_predict(rows: List[Dict[str, Any]], include_algos: bool = False) -> Dict[str, Any]:
    last = rows[-1]
    seq = [r["tx"] for r in rows]
    pred_tx, ti_le, algos = predict_fast_decay(seq, min_required=1)
    if pred_tx is None:
        pred_tx = "T" if seq.count("T") >= seq.count("X") else "X"
        ti_le = 50.0

    res: Dict[str, Any] = {
        "phien": last["phien"],
        "ket_qua": "TÀI" if last["tx"] == "T" else "XỈU",
        "chi_tiet": last["chi_tiet"],
        "tong": last["tong"],
        "phien du doan": _next_phien(last["phien"]),
        "du_doan": "TAI" if pred_tx == "T" else "XIU",
        "ti_le": ti_le,
        "cau": "".join(seq[-20:]),
    }
    if include_algos:
        res["algos"] = algos
    return res


def _build_thongke(rows: List[Dict[str, Any]], pred_now: Dict[str, Any]) -> Dict[str, Any]:
    seq = [r["tx"] for r in rows]
    if len(seq) <= 3:
        warmup = 1
    elif len(seq) < 12:
        warmup = 2
    else:
        warmup = min(15, max(5, len(seq) // 3))

    dung = 0
    sai = 0
    evals: List[Dict[str, Any]] = []

    for i in range(warmup, len(seq)):
        sub = seq[:i]
        p_tx, conf, _ = predict_fast_decay(sub, min_required=1)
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


def _build_v4_payload(channel: str, rows: Optional[List[Dict[str, Any]]], include_algos: bool = False) -> Dict[str, Any]:
    """Schema JSON chuẩn hóa phân nhóm cho giao diện Studio mới & client v4."""
    table_name = "BÀN HŨ LC79" if channel == "hu" else "BÀN MD5 LC79"
    with _cache_lock:
        err = _cache[channel].get("error")

    if not rows:
        return {
            "ok": False,
            "status": "waiting",
            "table": {"code": channel, "name": table_name},
            "message": "Đang chờ dữ liệu LC79...",
            "error": err or f"Không lấy được dữ liệu LC79 {channel.upper()}",
            "credit": CREDIT,
        }

    pred_raw = _build_predict(rows, include_algos=include_algos)
    tk = _build_thongke(rows, pred_raw)
    last = rows[-1]
    cau_str = pred_raw.get("cau") or ""
    cau_items = list(cau_str)

    prev_status = "N/A"
    ds = tk.get("danh_sach") or []
    if len(ds) > 1 and ds[1].get("kết quả"):
        prev_status = "ĐÚNG" if "✅" in ds[1]["kết quả"] else "SAI"

    streak_type = None
    streak_len = 0
    recent_bools: List[bool] = []
    for item in reversed(ds[1:]):
        kq_txt = item.get("kết quả") or ""
        if "✅" in kq_txt or "❌" in kq_txt:
            ok = "✅" in kq_txt
            recent_bools.append(ok)
            if streak_type is None:
                streak_type = "win" if ok else "loss"
                streak_len = 1
            elif (streak_type == "win") == ok:
                streak_len += 1
            else:
                break

    return {
        "ok": True,
        "status": "ok",
        "table": {"code": channel, "name": table_name},
        "prediction": {
            "session": pred_raw["phien du doan"],
            "side": pred_raw["du_doan"],
            "label": "TÀI" if pred_raw["du_doan"] == "TAI" else "XỈU",
            "confidence": pred_raw["ti_le"],
            "previous_result": prev_status,
            "algos": pred_raw.get("algos", []),
        },
        "last_round": {
            "session": last["phien"],
            "result": "TAI" if last["tx"] == "T" else "XIU",
            "label": "TÀI" if last["tx"] == "T" else "XỈU",
            "dice": last["xuc_xac"],
            "dice_text": last["chi_tiet"] or "N/A",
            "total": last["tong"],
        },
        "streak_history": {
            "pattern": cau_str,
            "items": cau_items,
            "count": len(cau_items),
            "cached_sessions": len(rows),
        },
        "stats": {
            "win": tk["dung"],
            "loss": tk["sai"],
            "total": tk["dung"] + tk["sai"],
            "rate": tk["ty_le_dung"],
            "streak_type": streak_type,
            "streak_len": streak_len,
            "recent": recent_bools[-10:],
        },
        "updated_at": datetime.now().strftime("%H:%M:%S • %d/%m/%Y"),
        "credit": CREDIT,
        "error": err,
    }


# ═══════════════════════════════════════════════════════
# GIAO DIỆN HTML MỚI (CYBER STUDIO v4.0 + MODAL 12 ALGO)
# ═══════════════════════════════════════════════════════
HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="vi" data-theme="dark">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0, maximum-scale=1.0, user-scalable=no">
<title>LC79 AI Studio • v4.0</title>
<meta name="theme-color" content="#07090f">
<link rel="manifest" href="/manifest.json">
<link rel="preconnect" href="https://fonts.googleapis.com">
<link href="https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@600;700;800&family=Plus+Jakarta+Sans:wght@500;600;700;800&display=swap" rel="stylesheet">
<style>
:root{
  --bg:#07090f;
  --surface:#0e121d;
  --surface-2:#141a29;
  --line:rgba(148,163,184,.14);
  --text:#f1f5f9;
  --muted:#94a3b8;
  --tai:#fb7185;
  --tai-bg:rgba(251,113,133,.14);
  --tai-bd:rgba(251,113,133,.38);
  --xiu:#38bdf8;
  --xiu-bg:rgba(56,189,248,.14);
  --xiu-bd:rgba(56,189,248,.38);
  --accent:#818cf8;
  --ok:#34d399;
  --bad:#f87171;
  --gold:#fbbf24;
}
[data-theme="light"]{
  --bg:#f4f6fb;
  --surface:#ffffff;
  --surface-2:#eef2f8;
  --line:rgba(15,23,42,.12);
  --text:#0f172a;
  --muted:#475569;
  --tai:#e11d48;
  --tai-bg:rgba(225,29,72,.1);
  --tai-bd:rgba(225,29,72,.3);
  --xiu:#0284c7;
  --xiu-bg:rgba(2,132,199,.1);
  --xiu-bd:rgba(2,132,199,.3);
  --accent:#4f46e5;
  --ok:#059669;
  --bad:#dc2626;
  --gold:#d97706;
}
*{margin:0;padding:0;box-sizing:border-box;-webkit-tap-highlight-color:transparent;}
body{
  font-family:'Plus Jakarta Sans',system-ui,sans-serif;
  background:var(--bg);
  color:var(--text);
  min-height:100vh;
  padding:16px 14px 44px;
  display:flex;
  justify-content:center;
  transition:background .25s,color .25s;
}
.mono{font-family:'JetBrains Mono',monospace;font-variant-numeric:tabular-nums;}
.app{width:100%;max-width:460px;display:flex;flex-direction:column;gap:12px;}

.topbar{
  display:flex;align-items:center;justify-content:space-between;
  padding:10px 14px;border-radius:16px;
  background:var(--surface);border:1px solid var(--line);
}
.brand{display:flex;align-items:center;gap:10px;}
.brand-badge{
  width:34px;height:34px;border-radius:10px;
  display:grid;place-items:center;font-size:17px;
  background:linear-gradient(135deg,var(--accent),#06b6d4);
  color:#fff;font-weight:800;
}
.brand-title{font-size:15px;font-weight:800;letter-spacing:.3px;}
.brand-sub{font-size:11px;color:var(--muted);}
.actions{display:flex;gap:6px;}
.tool-btn{
  width:34px;height:34px;border-radius:10px;
  border:1px solid var(--line);background:var(--surface-2);
  color:var(--text);font-size:14px;cursor:pointer;
  display:grid;place-items:center;transition:.15s;
}
.tool-btn.active{border-color:var(--accent);box-shadow:0 0 0 1px var(--accent);}

.seg-wrap{
  display:grid;grid-template-columns:1fr 1fr;gap:6px;
  padding:5px;border-radius:14px;
  background:var(--surface);border:1px solid var(--line);
}
.seg-btn{
  padding:10px;border:none;border-radius:10px;
  background:transparent;color:var(--muted);
  font-family:inherit;font-size:12px;font-weight:800;
  cursor:pointer;transition:.18s;
}
.seg-btn.active{
  background:var(--surface-2);color:var(--text);
  box-shadow:inset 0 0 0 1px var(--line);
}

.alert{
  padding:10px 12px;border-radius:12px;
  background:rgba(248,113,113,.12);border:1px solid rgba(248,113,113,.35);
  color:var(--bad);font-size:12px;font-weight:700;
}

.hero{
  padding:18px;border-radius:20px;
  background:var(--surface);border:1px solid var(--line);
  display:flex;flex-direction:column;gap:14px;
}
.hero-head{
  display:flex;align-items:center;justify-content:space-between;
  font-size:11px;font-weight:700;color:var(--muted);text-transform:uppercase;letter-spacing:.8px;
}
.live-pill{
  display:inline-flex;align-items:center;gap:6px;
  padding:4px 9px;border-radius:999px;
  background:var(--surface-2);border:1px solid var(--line);
  color:var(--text);font-size:11px;font-weight:700;
}
.live-dot{width:7px;height:7px;border-radius:50%;background:var(--ok);}

.pred-main{
  display:flex;align-items:center;justify-content:space-between;gap:12px;
  padding:14px 16px;border-radius:16px;
  background:var(--surface-2);border:1px solid var(--line);
}
.pred-main.tai{background:var(--tai-bg);border-color:var(--tai-bd);}
.pred-main.xiu{background:var(--xiu-bg);border-color:var(--xiu-bd);}
.pred-word{font-size:38px;font-weight:800;line-height:1.05;letter-spacing:1px;}
.pred-main.tai .pred-word{color:var(--tai);}
.pred-main.xiu .pred-word{color:var(--xiu);}
.pred-meta{text-align:right;}
.conf-num{font-size:22px;font-weight:800;}
.conf-caption{font-size:11px;color:var(--muted);}

.meter{height:7px;border-radius:999px;background:var(--surface-2);overflow:hidden;border:1px solid var(--line);}
.meter-bar{height:100%;width:0%;background:linear-gradient(90deg,var(--xiu),var(--accent),var(--tai));transition:width .35s ease;}

.metrics{display:grid;grid-template-columns:repeat(3,1fr);gap:8px;}
.tile{
  padding:10px 11px;border-radius:14px;
  background:var(--surface-2);border:1px solid var(--line);
}
.tile-k{font-size:10px;color:var(--muted);font-weight:700;text-transform:uppercase;letter-spacing:.5px;}
.tile-v{margin-top:4px;font-size:14px;font-weight:800;}
.tile-v.tai{color:var(--tai);}
.tile-v.xiu{color:var(--xiu);}
.tile-v.ok{color:var(--ok);}
.tile-v.bad{color:var(--bad);}

.panel{
  padding:14px 16px;border-radius:18px;
  background:var(--surface);border:1px solid var(--line);
}
.panel-top{
  display:flex;align-items:center;justify-content:space-between;
  margin-bottom:10px;
}
.panel-title{font-size:11px;font-weight:800;color:var(--muted);text-transform:uppercase;letter-spacing:.9px;}
.chips{display:flex;flex-wrap:wrap;gap:5px;}
.chip{
  width:25px;height:25px;border-radius:8px;
  display:grid;place-items:center;font-size:11px;font-weight:800;
  border:1px solid var(--line);
}
.chip.t{background:var(--tai-bg);border-color:var(--tai-bd);color:var(--tai);}
.chip.x{background:var(--xiu-bg);border-color:var(--xiu-bd);color:var(--xiu);}

.stat-grid{display:grid;grid-template-columns:repeat(3,1fr);gap:8px;margin-bottom:10px;}
.stat-box{
  padding:9px;border-radius:12px;text-align:center;
  background:var(--surface-2);border:1px solid var(--line);
}
.stat-val{font-size:17px;font-weight:800;}
.stat-val.w{color:var(--ok);}
.stat-val.l{color:var(--bad);}
.stat-val.r{color:var(--gold);}
.stat-lbl{font-size:10px;color:var(--muted);font-weight:700;text-transform:uppercase;margin-top:2px;}

.recent-row{display:flex;align-items:center;justify-content:space-between;gap:8px;flex-wrap:wrap;}
.streak-tag{
  padding:4px 10px;border-radius:999px;font-size:11px;font-weight:800;
  background:var(--surface-2);border:1px solid var(--line);
}
.dots{display:flex;gap:4px;}
.dot-cell{
  width:20px;height:20px;border-radius:6px;
  display:grid;place-items:center;font-size:10px;font-weight:800;
}
.dot-cell.ok{background:rgba(52,211,153,.16);color:var(--ok);border:1px solid rgba(52,211,153,.35);}
.dot-cell.bad{background:rgba(248,113,113,.16);color:var(--bad);border:1px solid rgba(248,113,113,.35);}

.btn-row{display:grid;grid-template-columns:1fr 1fr;gap:8px;}
.copy-cta{
  width:100%;padding:12px;border-radius:14px;
  border:1px solid var(--line);background:var(--surface-2);
  color:var(--text);font-family:inherit;font-size:12px;font-weight:800;
  cursor:pointer;transition:.15s;
}
.copy-cta:hover{border-color:var(--accent);}

.api-box{
  padding:12px 14px;border-radius:16px;
  background:var(--surface);border:1px solid var(--line);font-size:11px;
}
.api-box .ttl{font-weight:800;text-transform:uppercase;color:var(--muted);margin-bottom:6px;letter-spacing:.7px;}
.api-row{display:flex;justify-content:space-between;align-items:center;padding:5px 0;border-bottom:1px dashed var(--line);gap:6px;}
.api-row:last-child{border-bottom:none;}
.api-row a{color:var(--accent);text-decoration:none;font-weight:700;word-break:break-all;}

.footer{text-align:center;font-size:11px;color:var(--muted);line-height:1.7;}
.footer .credit{color:var(--gold);font-weight:700;}

.toast{
  position:fixed;bottom:20px;left:50%;transform:translateX(-50%) translateY(70px);
  padding:10px 16px;border-radius:12px;
  background:var(--surface-2);border:1px solid var(--accent);
  color:var(--text);font-size:12px;font-weight:700;
  opacity:0;transition:.25s;z-index:999;pointer-events:none;max-width:92%;
}
.toast.show{opacity:1;transform:translateX(-50%) translateY(0);}

.modal-overlay{position:fixed;inset:0;background:rgba(0,0,0,.75);z-index:10001;display:none;justify-content:center;align-items:center;padding:14px;}
.modal-overlay.active{display:flex;}
.modal-box{width:100%;max-width:460px;background:var(--surface);border:1px solid var(--line);border-radius:18px;padding:16px;max-height:82vh;display:flex;flex-direction:column;}
.modal-header{display:flex;justify-content:space-between;align-items:center;font-weight:800;font-size:13px;margin-bottom:12px;padding-bottom:8px;border-bottom:1px solid var(--line);}
.close-btn{cursor:pointer;font-size:18px;font-weight:800;color:var(--muted);}
.detail-item{padding:8px 4px;border-bottom:1px dashed var(--line);display:flex;justify-content:space-between;align-items:center;font-size:12px;}
.detail-item:last-child{border-bottom:none;}
.d-pred{padding:2px 8px;border-radius:8px;font-size:11px;font-weight:800;}
.d-pred.t{background:var(--tai-bg);color:var(--tai);border:1px solid var(--tai-bd);}
.d-pred.x{background:var(--xiu-bg);color:var(--xiu);border:1px solid var(--xiu-bd);}
</style>
</head>
<body>
<main class="app">
  <header class="topbar">
    <div class="brand">
      <div class="brand-badge">⚡</div>
      <div>
        <div class="brand-title">LC79 AI Studio</div>
        <div class="brand-sub" id="updatedAt">Đang đồng bộ...</div>
      </div>
    </div>
    <div class="actions">
      <button class="tool-btn" id="soundBtn" onclick="toggleSound()" title="Âm thanh">🔊</button>
      <button class="tool-btn" id="notifBtn" onclick="toggleNotif()" title="Thông báo">🔔</button>
      <button class="tool-btn" id="themeBtn" onclick="toggleTheme()" title="Giao diện">🌓</button>
    </div>
  </header>

  <nav class="seg-wrap">
    <button class="seg-btn active" data-bang="hu" onclick="switchTab('hu')">🎰 Hũ LC79</button>
    <button class="seg-btn" data-bang="md5" onclick="switchTab('md5')">💎 MD5 LC79</button>
  </nav>

  <div id="errorBox"></div>

  <section class="hero">
    <div class="hero-head">
      <span>Phiên dự đoán <strong class="mono" id="predSession">#--</strong></span>
      <span class="live-pill"><span class="live-dot"></span>Auto 2s</span>
    </div>

    <div class="pred-main" id="predBox">
      <div class="pred-word mono" id="predWord">CHỜ</div>
      <div class="pred-meta">
        <div class="conf-num mono" id="confVal">0%</div>
        <div class="conf-caption">Độ tin cậy</div>
      </div>
    </div>

    <div class="meter"><div class="meter-bar" id="confBar"></div></div>

    <div class="metrics">
      <div class="tile">
        <div class="tile-k">Phiên trước</div>
        <div class="tile-v mono" id="prevSession">#--</div>
      </div>
      <div class="tile">
        <div class="tile-k">Kết quả</div>
        <div class="tile-v mono" id="prevResult">--</div>
      </div>
      <div class="tile">
        <div class="tile-k">Xúc xắc / Tổng</div>
        <div class="tile-v mono" id="diceSum">--</div>
      </div>
      <div class="tile">
        <div class="tile-k">Ván trước</div>
        <div class="tile-v mono" id="prevCheck">--</div>
      </div>
      <div class="tile">
        <div class="tile-k">Bàn đang chọn</div>
        <div class="tile-v" id="tableLabel">--</div>
      </div>
      <div class="tile">
        <div class="tile-k">Bộ nhớ cầu</div>
        <div class="tile-v mono" id="cachedCount">0</div>
      </div>
    </div>
  </section>

  <section class="panel">
    <div class="panel-top">
      <span class="panel-title">Chuỗi cầu gần nhất</span>
      <span class="mono" style="font-size:11px;color:var(--muted)" id="cauCount">0 phiên</span>
    </div>
    <div class="chips" id="cauList"></div>
  </section>

  <section class="panel">
    <div class="panel-top">
      <span class="panel-title">Hiệu suất 12 thuật toán</span>
      <span class="mono" style="font-size:11px;color:var(--muted)" id="stTotal">0 lượt</span>
    </div>
    <div class="stat-grid">
      <div class="stat-box">
        <div class="stat-val w mono" id="stWin">0</div>
        <div class="stat-lbl">Đúng</div>
      </div>
      <div class="stat-box">
        <div class="stat-val l mono" id="stLoss">0</div>
        <div class="stat-lbl">Sai</div>
      </div>
      <div class="stat-box">
        <div class="stat-val r mono" id="stRate">0%</div>
        <div class="stat-lbl">Tỉ lệ</div>
      </div>
    </div>
    <div class="recent-row">
      <span class="streak-tag mono" id="stStreak" style="display:none"></span>
      <div class="dots" id="stRecent"></div>
    </div>
  </section>

  <div class="btn-row">
    <button class="copy-cta" onclick="copyResult()">Sao chép nhận định</button>
    <button class="copy-cta" onclick="openDetail()">Chi tiết 12 thuật toán</button>
  </div>

  <div class="api-box">
    <div class="ttl">Endpoints JSON API (LC79)</div>
    <div class="api-row"><span>Dự đoán:</span><a id="lnkPred" href="/api/lc79/hu" target="_blank">/api/lc79/hu</a></div>
    <div class="api-row"><span>Thống kê:</span><a id="lnkTk" href="/api/lc79/hu/thongke" target="_blank">/api/lc79/hu/thongke</a></div>
    <div class="api-row"><span>Lịch sử:</span><a id="lnkHis" href="/api/lc79/hu/history" target="_blank">/api/lc79/hu/history</a></div>
  </div>

  <footer class="footer">
    <div>12-Algo Fast-Decay Precision • v4.0</div>
    <div class="credit" id="credit"></div>
  </footer>
</main>

<div class="modal-overlay" id="detail-modal" onclick="if(event.target===this)closeModals()">
  <div class="modal-box">
    <div class="modal-header">
      <span>12 Thuật Toán Bỏ Phiếu</span>
      <span class="close-btn" onclick="closeModals()">✕</span>
    </div>
    <div style="overflow-y:auto;flex:1;" id="detailContent"></div>
  </div>
</div>

<div id="toast" class="toast"></div>

<script>
let currentBang = 'hu';
let lastPhiens = { hu: null, md5: null };
let lastAlgos = [];
let soundOn = localStorage.getItem('lc79_sound') !== 'false';
let theme = localStorage.getItem('lc79_theme') || 'dark';
let audioCtx;

function playSound(type) {
  if (!soundOn) return;
  try {
    if (!audioCtx) audioCtx = new (window.AudioContext || window.webkitAudioContext)();
    if (audioCtx.state === 'suspended') audioCtx.resume();
    const osc = audioCtx.createOscillator();
    const gain = audioCtx.createGain();
    osc.connect(gain);
    gain.connect(audioCtx.destination);
    if (type === 'new') {
      osc.type = 'sine';
      osc.frequency.setValueAtTime(880, audioCtx.currentTime);
      osc.frequency.exponentialRampToValueAtTime(1200, audioCtx.currentTime + 0.1);
      gain.gain.setValueAtTime(0.08, audioCtx.currentTime);
      gain.gain.exponentialRampToValueAtTime(0.01, audioCtx.currentTime + 0.1);
      osc.start();
      osc.stop(audioCtx.currentTime + 0.1);
    } else if (type === 'win') {
      osc.type = 'triangle';
      osc.frequency.setValueAtTime(600, audioCtx.currentTime);
      osc.frequency.setValueAtTime(900, audioCtx.currentTime + 0.15);
      gain.gain.setValueAtTime(0.08, audioCtx.currentTime);
      gain.gain.exponentialRampToValueAtTime(0.01, audioCtx.currentTime + 0.25);
      osc.start();
      osc.stop(audioCtx.currentTime + 0.25);
    }
  } catch (e) {}
}

function syncControls() {
  document.documentElement.setAttribute('data-theme', theme);
  const sBtn = document.getElementById('soundBtn');
  sBtn.textContent = soundOn ? '🔊' : '🔇';
  sBtn.classList.toggle('active', soundOn);
}
syncControls();

function toggleSound() {
  soundOn = !soundOn;
  localStorage.setItem('lc79_sound', soundOn);
  syncControls();
  if (soundOn) playSound('new');
}

function toggleTheme() {
  theme = theme === 'dark' ? 'light' : 'dark';
  localStorage.setItem('lc79_theme', theme);
  syncControls();
}

function toggleNotif() {
  if (!('Notification' in window)) {
    showToast('Trình duyệt không hỗ trợ thông báo');
    return;
  }
  if (Notification.permission === 'granted') {
    document.getElementById('notifBtn').classList.add('active');
    showToast('Thông báo đã sẵn sàng');
  } else if (Notification.permission !== 'denied') {
    Notification.requestPermission().then(p => {
      if (p === 'granted') {
        document.getElementById('notifBtn').classList.add('active');
        showToast('Đã bật thông báo');
      }
    });
  } else {
    showToast('Thông báo đang bị chặn trên trình duyệt');
  }
}

if ('Notification' in window && Notification.permission === 'granted') {
  document.getElementById('notifBtn').classList.add('active');
}

function showToast(msg) {
  const el = document.getElementById('toast');
  el.textContent = msg;
  el.classList.add('show');
  setTimeout(() => el.classList.remove('show'), 2300);
}

function closeModals() {
  document.querySelectorAll('.modal-overlay').forEach(m => m.classList.remove('active'));
}

function baseUrl(bang) {
  return bang === 'md5' ? '/api/lc79/md5' : '/api/lc79/hu';
}

function switchTab(bang) {
  if (bang === currentBang) return;
  currentBang = bang;
  document.querySelectorAll('.seg-btn').forEach(b => b.classList.toggle('active', b.dataset.bang === bang));
  document.getElementById('predWord').textContent = 'ĐỢI';
  document.getElementById('predBox').className = 'pred-main';

  const base = baseUrl(bang);
  document.getElementById('lnkPred').href = base;
  document.getElementById('lnkPred').textContent = base;
  document.getElementById('lnkTk').href = base + '/thongke';
  document.getElementById('lnkTk').textContent = base + '/thongke';
  document.getElementById('lnkHis').href = base + '/history';
  document.getElementById('lnkHis').textContent = base + '/history';

  fetchData();
}

function copyResult() {
  const word = document.getElementById('predWord').textContent;
  const phien = document.getElementById('predSession').textContent;
  const conf = document.getElementById('confVal').textContent;
  if (word === 'CHỜ' || word === 'ĐỢI') return;
  const text = `LC79 ${currentBang.toUpperCase()} | ${phien} | ${word} (${conf})`;
  navigator.clipboard.writeText(text).then(() => showToast('Đã sao chép: ' + text));
}

function openDetail() {
  document.getElementById('detail-modal').classList.add('active');
  renderDetail();
}

function renderDetail() {
  const el = document.getElementById('detailContent');
  if (!lastAlgos || !lastAlgos.length) {
    el.innerHTML = '<div style="padding:14px;text-align:center;font-weight:700;">Chưa có dữ liệu chi tiết</div>';
    return;
  }
  el.innerHTML = lastAlgos.map((d, i) => {
    const cls = d.vote === 'TÀI' ? 't' : (d.vote === 'XỈU' ? 'x' : '');
    return `
      <div class="detail-item">
        <div>
          <div style="font-weight:700;">${i + 1}. ${d.name}</div>
          <div style="font-size:10px;color:var(--muted);">Trọng số: ${d.weight}%</div>
        </div>
        <span class="d-pred mono ${cls}">${d.vote}</span>
      </div>`;
  }).join('');
}

async function fetchData() {
  const base = baseUrl(currentBang);
  try {
    const res = await fetch(base + '?format=v4&detail=1');
    const data = await res.json();
    render(data);
  } catch (e) {
    document.getElementById('errorBox').innerHTML = '<div class="alert">Mất kết nối tới máy chủ</div>';
  }
}

function render(d) {
  document.getElementById('errorBox').innerHTML = d.error ? `<div class="alert">${d.error}</div>` : '';
  document.getElementById('credit').textContent = d.credit || '';
  document.getElementById('tableLabel').textContent = (d.table && d.table.name) || currentBang.toUpperCase();

  if (!d.ok || !d.prediction || !d.last_round) {
    document.getElementById('predWord').textContent = 'CHỜ';
    document.getElementById('predBox').className = 'pred-main';
    return;
  }

  const pred = d.prediction;
  const last = d.last_round;
  const cau = d.streak_history || { pattern: '', items: [], count: 0, cached_sessions: 0 };
  const stats = d.stats || { win: 0, loss: 0, total: 0, rate: 0, recent: [] };
  lastAlgos = pred.algos || [];

  if (lastPhiens[currentBang] !== null && lastPhiens[currentBang] !== pred.session) {
    playSound('new');
    if (pred.previous_result === 'ĐÚNG') {
      playSound('win');
      showToast('Ván trước dự đoán ĐÚNG');
    }
    if ('Notification' in window && Notification.permission === 'granted' && document.hidden) {
      new Notification('LC79 AI Studio • Phiên #' + pred.session, {
        body: `Nhận định: ${pred.label} • Độ tin cậy ${pred.confidence}%`
      });
    }
  }
  lastPhiens[currentBang] = pred.session;

  const isTai = pred.side === 'TAI';
  const box = document.getElementById('predBox');
  box.className = 'pred-main ' + (isTai ? 'tai' : 'xiu');
  document.getElementById('predWord').textContent = isTai ? 'TÀI' : 'XỈU';
  document.getElementById('confVal').textContent = pred.confidence + '%';
  document.getElementById('confBar').style.width = pred.confidence + '%';

  document.getElementById('predSession').textContent = '#' + pred.session;
  document.getElementById('prevSession').textContent = '#' + last.session;

  const resEl = document.getElementById('prevResult');
  resEl.textContent = last.label;
  resEl.className = 'tile-v mono ' + (last.result === 'TAI' ? 'tai' : 'xiu');

  const diceTxt = last.dice_text && last.dice_text !== 'N/A' ? `${last.dice_text} (${last.total})` : `${last.total}`;
  document.getElementById('diceSum').textContent = diceTxt;

  const chkEl = document.getElementById('prevCheck');
  chkEl.textContent = pred.previous_result;
  chkEl.className = 'tile-v mono ' + (pred.previous_result === 'ĐÚNG' ? 'ok' : (pred.previous_result === 'SAI' ? 'bad' : ''));

  document.getElementById('cachedCount').textContent = cau.cached_sessions + ' phiên';
  document.getElementById('updatedAt').textContent = d.updated_at || '--';
  document.getElementById('cauCount').textContent = (cau.items.length || 0) + ' phiên';

  document.getElementById('cauList').innerHTML = (cau.items || []).map(c =>
    `<span class="chip mono ${c === 'T' ? 't' : 'x'}">${c}</span>`
  ).join('');

  document.getElementById('stTotal').textContent = stats.total + ' lượt';
  document.getElementById('stWin').textContent = stats.win;
  document.getElementById('stLoss').textContent = stats.loss;
  document.getElementById('stRate').textContent = stats.rate + '%';

  const stStreak = document.getElementById('stStreak');
  if (stats.streak_type && stats.streak_len > 0) {
    stStreak.style.display = 'inline-flex';
    stStreak.textContent = stats.streak_type === 'win'
      ? `Chuỗi thắng: ${stats.streak_len}`
      : `Chuỗi thua: ${stats.streak_len}`;
  } else {
    stStreak.style.display = 'none';
  }

  document.getElementById('stRecent').innerHTML = (stats.recent || []).map(ok =>
    `<span class="dot-cell mono ${ok ? 'ok' : 'bad'}">${ok ? '✓' : '✕'}</span>`
  ).join('');

  if (document.getElementById('detail-modal').classList.contains('active')) renderDetail();
}

if ('serviceWorker' in navigator) {
  window.addEventListener('load', () => navigator.serviceWorker.register('/sw.js').catch(() => {}));
}

fetchData();
setInterval(fetchData, 2000);
</script>
</body>
</html>
"""


# ═══════════════════════════════════════════════════════
# ROUTES: HTML TRANG CHỦ + GET JSON API (LC79)
# ═══════════════════════════════════════════════════════
@app.route("/", methods=["GET"])
def index():
    return render_template_string(HTML_TEMPLATE)


def _predict_response(channel: str):
    rows = _fetch(channel, force=(request.args.get("force") == "1"))
    include_algos = (request.args.get("detail") == "1")
    if request.args.get("format") == "v4":
        status = 200 if rows else 502
        return _json_resp(_build_v4_payload(channel, rows, include_algos=include_algos), status=status)
    if not rows:
        return _json_resp({"success": False, "error": f"Không lấy được dữ liệu LC79 {channel.upper()}"}, status=502)
    return _json_resp(_build_predict(rows, include_algos=include_algos))


def _thongke_response(channel: str):
    rows = _fetch(channel, force=(request.args.get("force") == "1"))
    if not rows:
        return _json_resp({"success": False, "error": f"Không lấy được dữ liệu LC79 {channel.upper()}"}, status=502)
    pred_now = _build_predict(rows)
    return _json_resp(_build_thongke(rows, pred_now))


def _history_response(channel: str):
    rows = _fetch(channel, force=(request.args.get("force") == "1"))
    if not rows:
        return _json_resp({"success": False, "error": f"Không lấy được dữ liệu LC79 {channel.upper()}"}, status=502)
    return _json_resp(_build_history(rows, request.args.get("limit")))


@app.route("/api/lc79/hu", methods=["GET"])
@app.route("/api/hu", methods=["GET"])
def get_lc79_hu():
    return _predict_response("hu")


@app.route("/api/lc79/hu/thongke", methods=["GET"])
@app.route("/api/hu/thongke", methods=["GET"])
def get_lc79_hu_thongke():
    return _thongke_response("hu")


@app.route("/api/lc79/hu/history", methods=["GET"])
@app.route("/api/hu/history", methods=["GET"])
def get_lc79_hu_history():
    return _history_response("hu")


@app.route("/api/lc79/md5", methods=["GET"])
@app.route("/api/md5", methods=["GET"])
def get_lc79_md5():
    return _predict_response("md5")


@app.route("/api/lc79/md5/thongke", methods=["GET"])
@app.route("/api/md5/thongke", methods=["GET"])
def get_lc79_md5_thongke():
    return _thongke_response("md5")


@app.route("/api/lc79/md5/history", methods=["GET"])
@app.route("/api/md5/history", methods=["GET"])
def get_lc79_md5_history():
    return _history_response("md5")


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=False, threaded=True)
