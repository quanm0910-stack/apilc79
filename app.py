# -*- coding: utf-8 -*-
"""
LC79 Hũ + MD5 API & Giao diện Neo Brutalism
Thuật toán: 12-Algo Fast-Decay Precision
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
# CẤU HÌNH UPSTREAM & SERVER (LC79)
# ═══════════════════════════════════════════════════════
LC79_HU_UPSTREAM = [
    u.strip()
    for u in (
        os.environ.get("LC79_HU_UPSTREAM", "").strip()
        or os.environ.get("LC79_UPSTREAM", "").strip()
        or "https://wtx.tele68.com/v1/tx/lite-sessions?cp=R&cl=R&pf=web&at=897ccdd1391cdbb50091fe7cd3283dd7"
    ).split(",")
    if u.strip()
]
LC79_MD5_UPSTREAM = [
    u.strip()
    for u in (
        os.environ.get("LC79_MD5_UPSTREAM", "").strip()
        or "https://wtxmd52.tele68.com/v1/txmd5/sessions?cp=R&cl=R&pf=web&at=897ccdd1391cdbb50091fe7cd3283dd7"
    ).split(",")
    if u.strip()
]
CREDIT = os.environ.get("API_CREDIT", "@Joyboy36vn")
TARGET_SESSIONS = max(20, min(int(os.environ.get("TX_TARGET_SESSIONS", "1000")), 3000))
CACHE_TTL = float(os.environ.get("TX_CACHE_TTL", "2.5"))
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
FDI = FDA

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
        "background_color": "#F0F0F0",
        "theme_color": "#F0F0F0",
        "icons": [{
            "src": "data:image/svg+xml,<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 100 100'><text y='.9em' font-size='90'>🎲</text></svg>",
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
import threading

_cache: Dict[str, Dict[str, Any]] = {
    "hu": {"rows": [], "by_id": {}, "ts": 0.0, "last_error": None},
    "md5": {"rows": [], "by_id": {}, "ts": 0.0, "last_error": None},
}
_cache_lock = threading.Lock()
_http = requests.Session()

BROWSER_HEADERS = {
    "User-Agent": "Mozilla/5.0 (Linux; Android 10; K) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Mobile Safari/537.36",
    "Accept": "application/json, text/plain, */*",
    "Referer": "https://tele68.com/",
    "Origin": "https://tele68.com",
}


def _with_cache_buster(url: str) -> str:
    sep = "&" if "?" in url else "?"
    return f"{url}{sep}_t={int(time.time() * 1000)}"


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
    # Nếu payload là JSON string thì parse lại
    if isinstance(payload, str):
        try:
            payload = json.loads(payload)
        except Exception:
            return []

    candidate_dicts: List[Dict[str, Any]] = []

    # Ưu tiên mảng phiên trực tiếp nếu có
    if isinstance(payload, list):
        for x in payload:
            if isinstance(x, dict):
                candidate_dicts.append(x)
    elif isinstance(payload, dict):
        # Tìm danh sách phiên ở các key phổ biến trước
        found_list = False
        for key_path in (
            ("list",), ("data",), ("history",), ("items",), ("records",), ("sessions",), ("rows",),
            ("data", "list"), ("data", "items"), ("data", "history"), ("data", "records"), ("data", "sessions"),
        ):
            cur: Any = payload
            ok = True
            for kp in key_path:
                if isinstance(cur, dict) and kp in cur:
                    cur = cur[kp]
                else:
                    ok = False
                    break
            if ok and isinstance(cur, list) and cur and any(isinstance(i, dict) for i in cur):
                candidate_dicts.extend([i for i in cur if isinstance(i, dict)])
                found_list = True

        # Nếu không tìm thấy list trực tiếp, duyệt đệ quy nhưng chỉ gom các dict có thông tin phiên/xúc xắc/kết quả
        def _walk(o: Any):
            if isinstance(o, dict):
                has_id = _pick(o, ("phien", "id", "session", "sessionId", "session_id", "round", "issue", "ky")) is not None
                has_dice = _pick(o, ("xuc_xac", "xucxac", "dice", "dices", "xx", "dices_result")) is not None
                has_res = _pick(o, ("ket_qua", "ketqua", "resultTruyenThong", "result", "kq", "tx", "taixiu", "side")) is not None
                has_tot = _pick(o, ("tong", "total", "point", "diem", "sum", "score")) is not None
                if (has_id and (has_dice or has_res or has_tot)) or (has_dice and (has_res or has_tot)):
                    if o not in candidate_dicts:
                        candidate_dicts.append(o)
                for v in o.values():
                    _walk(v)
            elif isinstance(o, list):
                for v in o:
                    _walk(v)

        if not found_list:
            _walk(payload)
        else:
            # Vẫn quét thêm nếu có phiên nằm lồng sâu hơn
            _walk(payload)

    rows: List[Dict[str, Any]] = []
    for idx, it in enumerate(candidate_dicts):
        raw_id = _pick(it, ("phien", "id", "session", "sessionId", "session_id", "round", "issue", "ky"))
        raw_res = _pick(it, ("ket_qua", "ketqua", "resultTruyenThong", "result", "kq", "tx", "taixiu", "side"))
        tx = _norm_tx(raw_res)

        dices: List[int] = []
        raw_dice = _pick(it, ("xuc_xac", "xucxac", "dice", "dices", "xx", "dices_result"))
        if isinstance(raw_dice, str):
            nums = re.findall(r"[1-6]", raw_dice)
            if len(nums) >= 3:
                dices = [int(n) for n in nums[:3]]
        elif isinstance(raw_dice, (list, tuple)):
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

        # Bỏ qua dict không có id phiên thực sự nếu không có xúc xắc
        if raw_id is None and len(dices) < 3:
            continue

        pid = _parse_phien(raw_id, idx)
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
    urls = LC79_HU_UPSTREAM if channel == "hu" else LC79_MD5_UPSTREAM
    now = time.time()

    with _cache_lock:
        slot = _cache[channel]
        if not force and slot["rows"] and (now - slot["ts"]) < CACHE_TTL:
            return list(slot["rows"])
        fallback_rows = list(slot["rows"]) if slot["rows"] else None

    if not urls:
        return fallback_rows

    last_err = "Upstream trống"
    for base_url in urls:
        for attempt in range(1, HTTP_RETRIES + 1):
            try:
                try:
                    resp = _http.get(_with_cache_buster(base_url), headers=BROWSER_HEADERS, timeout=HTTP_TIMEOUT)
                    resp.raise_for_status()
                except requests.exceptions.SSLError:
                    resp = _http.get(_with_cache_buster(base_url), headers=BROWSER_HEADERS, timeout=HTTP_TIMEOUT, verify=False)
                    resp.raise_for_status()
                try:
                    payload = resp.json()
                except Exception:
                    payload = json.loads(resp.text)
                fresh_rows = _extract_rows(payload)
                if fresh_rows:
                    with _cache_lock:
                        slot = _cache[channel]
                        by_id: Dict[str, Dict[str, Any]] = slot["by_id"]
                        for r in fresh_rows:
                            by_id[str(r["phien"])] = r

                        merged = list(by_id.values())
                        if all(isinstance(r["phien"], int) for r in merged):
                            merged.sort(key=lambda r: r["phien"])

                        if len(merged) > TARGET_SESSIONS:
                            merged = merged[-TARGET_SESSIONS:]
                            slot["by_id"] = {str(r["phien"]): r for r in merged}

                        slot["rows"] = merged
                        slot["ts"] = time.time()
                        slot["last_error"] = None
                        return list(merged)
                last_err = "Không parse được phiên hợp lệ từ upstream"
            except Exception as exc:
                last_err = f"{type(exc).__name__}: {exc}"
                log.warning("[lc79:%s] url attempt %d failed: %s", channel, attempt, last_err)
                if attempt < HTTP_RETRIES:
                    time.sleep(0.5 * attempt)

    with _cache_lock:
        _cache[channel]["last_error"] = last_err
        return list(_cache[channel]["rows"]) if _cache[channel]["rows"] else None


# ═══════════════════════════════════════════════════════
# BUILD JSON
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

    res = {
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
    if len(seq) <= 1:
        warmup = 1
    elif len(seq) < 10:
        warmup = 1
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


# ═══════════════════════════════════════════════════════
# GIAO DIỆN HTML NEO BRUTALISM
# ═══════════════════════════════════════════════════════
HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="vi">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0, maximum-scale=1.0, user-scalable=no">
<title>Tài Xỉu AI • LC79 Neo Brutalism</title>
<meta name="theme-color" content="#F0F0F0">
<link rel="manifest" href="/manifest.json">
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Mono:wght@700&display=swap');
*{box-sizing:border-box;margin:0;padding:0;font-family:'Space Mono','Courier New',monospace;user-select:none;-webkit-user-select:none;}
html,body{width:100%;min-height:100%;overflow-x:hidden;background:#F0F0F0;}
body{padding:16px 12px 44px;display:flex;justify-content:center;}
.wrap{width:100%;max-width:480px;}

.brand{text-align:center;margin-bottom:14px;}
.brand h1{font-size:21px;font-weight:900;letter-spacing:2px;text-transform:uppercase;background:#FFFF00;display:inline-block;padding:6px 14px;border:3px solid #000;box-shadow:4px 4px 0 #000;}
.brand p{font-size:10px;color:#333;margin-top:8px;font-weight:700;letter-spacing:1px;text-transform:uppercase;}

.tabs{display:flex;gap:0;margin-bottom:14px;border:3px solid #000;box-shadow:4px 4px 0 #000;}
.tab{flex:1;padding:12px 10px;text-align:center;font-size:12px;font-weight:900;letter-spacing:.5px;cursor:pointer;color:#000;background:#FFF;text-transform:uppercase;transition:.15s;}
.tab.active{background:#00FF00;}
.tab+.tab{border-left:3px solid #000;}

.card{background:#FFF;border:3px solid #000;box-shadow:6px 6px 0 #000;padding:16px;margin-bottom:14px;}
.pred-label{font-size:10px;color:#000;text-transform:uppercase;letter-spacing:2px;text-align:center;margin-bottom:12px;font-weight:900;background:#FFFF00;display:inline-block;padding:3px 10px;border:2px solid #000;margin-left:50%;transform:translateX(-50%);}
.pred-side{text-align:center;font-size:52px;font-weight:900;line-height:1;letter-spacing:3px;padding:8px 0;transition:.25s;}
.pred-side.tai{color:#FF2222;text-shadow:3px 3px 0 #000;}
.pred-side.xiu{color:#0066FF;text-shadow:3px 3px 0 #000;}
.pred-side.waiting{font-size:18px;color:#888;letter-spacing:1px;}

.conf-wrap{display:flex;align-items:center;justify-content:center;gap:10px;margin-top:12px;}
.conf-chip{display:inline-flex;align-items:center;gap:8px;padding:6px 12px;background:#F0F0F0;border:2px solid #000;box-shadow:2px 2px 0 #000;}
.conf-chip .lbl{font-size:10px;color:#000;text-transform:uppercase;letter-spacing:1px;font-weight:900;}
.conf-chip .val{font-size:14px;font-weight:900;color:#000;}
.conf-bar{width:90px;height:8px;background:#FFF;border:2px solid #000;overflow:hidden;}
.conf-fill{height:100%;width:0%;background:#00FF00;transition:width .4s;}

.grid{display:grid;grid-template-columns:1fr 1fr;gap:8px;margin-top:16px;}
.info{background:#F0F0F0;border:2px solid #000;padding:8px 10px;box-shadow:2px 2px 0 #000;}
.info .k{font-size:9px;color:#000;text-transform:uppercase;letter-spacing:1px;font-weight:900;margin-bottom:3px;}
.info .v{font-size:14px;font-weight:900;letter-spacing:.5px;color:#000;}
.v.tai{color:#FF2222;}
.v.xiu{color:#0066FF;}
.v.ok{color:#00AA00;}
.v.bad{color:#CC0000;}
.info .v.small{font-size:11px;}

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
.stat-pill.win .num{color:#00AA00;}
.stat-pill.loss .num{color:#CC0000;}
.stat-pill.rate .num{color:#FF8800;}
.recent-list{display:flex;gap:3px;flex-wrap:wrap;margin-top:6px;}
.recent-cell{width:22px;height:22px;display:flex;align-items:center;justify-content:center;font-size:10px;font-weight:900;border:2px solid #000;}
.recent-cell.ok{background:#00FF00;}
.recent-cell.bad{background:#FF5555;}

.copy-btn{display:flex;align-items:center;justify-content:center;gap:8px;width:100%;margin-top:12px;padding:11px;background:#FFFF00;border:3px solid #000;color:#000;font-weight:900;font-size:12px;cursor:pointer;box-shadow:4px 4px 0 #000;text-transform:uppercase;}
.copy-btn:active{transform:translate(4px,4px);box-shadow:0 0 0 #000;}

.api-box{margin-top:14px;padding:10px;background:#FFF;border:3px solid #000;box-shadow:4px 4px 0 #000;font-size:11px;}
.api-box .ttl{font-weight:900;text-transform:uppercase;margin-bottom:6px;background:#00FF00;display:inline-block;padding:2px 6px;border:2px solid #000;}
.api-row{display:flex;justify-content:space-between;align-items:center;padding:4px 0;border-bottom:1px dashed #999;gap:6px;}
.api-row:last-child{border-bottom:none;}
.api-row a{color:#0055CC;text-decoration:none;font-weight:900;word-break:break-all;}

.err{background:#FF5555;border:3px solid #000;color:#000;padding:10px 14px;font-size:12px;margin-bottom:12px;font-weight:900;box-shadow:4px 4px 0 #000;text-transform:uppercase;}
.foot{text-align:center;font-size:11px;color:#555;margin-top:14px;font-weight:700;}
.dot{display:inline-block;width:8px;height:8px;background:#00AA00;border:2px solid #000;margin-right:6px;vertical-align:middle;}
.credit{margin-top:8px;font-size:11px;color:#000;font-weight:900;background:#FFFF00;display:inline-block;padding:3px 10px;border:2px solid #000;box-shadow:2px 2px 0 #000;}

.toast{position:fixed;bottom:24px;left:50%;transform:translateX(-50%) translateY(80px);background:#000;color:#FFFF00;padding:12px 20px;border:3px solid #FFFF00;font-size:12px;font-weight:900;box-shadow:4px 4px 0 #FFFF00;opacity:0;transition:.3s;z-index:9999;pointer-events:none;text-transform:uppercase;max-width:90%;}
.toast.show{opacity:1;transform:translateX(-50%) translateY(0);}

.modal-overlay{position:fixed;inset:0;background:rgba(0,0,0,.85);z-index:10001;display:none;justify-content:center;align-items:center;padding:14px;}
.modal-overlay.active{display:flex;}
.modal-box{width:100%;max-width:480px;background:#FFF;border:4px solid #000;padding:16px;box-shadow:8px 8px 0 #FF00FF;max-height:85vh;display:flex;flex-direction:column;}
.modal-header{display:flex;justify-content:space-between;align-items:center;font-weight:900;font-size:14px;text-transform:uppercase;margin-bottom:12px;border-bottom:3px solid #000;padding-bottom:8px;}
.close-btn{cursor:pointer;font-size:20px;font-weight:900;}
.detail-item{padding:7px 4px;border-bottom:1px dashed #000;display:flex;justify-content:space-between;align-items:center;font-size:11px;font-weight:800;}
.detail-item:last-child{border-bottom:none;}
.d-pred{padding:2px 6px;border:2px solid #000;font-size:10px;font-weight:900;}
.d-pred.t{background:#FF5555;}
.d-pred.x{background:#55AAFF;}
</style>
</head>
<body>
<div class="wrap">

  <div class="brand">
    <h1>🎲 TÀI XỈU AI • LC79</h1>
    <p>12-Algo Fast-Decay Precision</p>
  </div>

  <div class="tabs">
    <div class="tab active" data-bang="hu" onclick="switchTab('hu')">🎰 HŨ</div>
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
      </div>
    </div>

    <div class="grid">
      <div class="info"><div class="k">Phiên Dự Đoán</div><div class="v" id="phienDuDoan">--</div></div>
      <div class="info"><div class="k">Phiên Trước</div><div class="v" id="phienTruoc">--</div></div>
      <div class="info"><div class="k">Kết Quả Trước</div><div class="v" id="ketqua">--</div></div>
      <div class="info"><div class="k">Xúc Xắc / Tổng</div><div class="v" id="xucxac">--</div></div>
      <div class="info"><div class="k">Ván Trước</div><div class="v" id="vantruoc">--</div></div>
      <div class="info"><div class="k">Cập Nhật</div><div class="v small" id="thoigian">--</div></div>
    </div>

    <div class="cau-box">
      <div class="cau-title">CẦU 20 PHIÊN GẦN NHẤT</div>
      <div class="cau-list" id="cauList"></div>
    </div>

    <div class="stats-box">
      <div class="stats-title">THỐNG KÊ BACKTEST (<span id="stTotal">0</span> PHIÊN)</div>
      <div class="stats-row">
        <div class="stat-pill win"><div class="num" id="stWin">0</div><div class="lbl">Đúng</div></div>
        <div class="stat-pill loss"><div class="num" id="stLoss">0</div><div class="lbl">Sai</div></div>
        <div class="stat-pill rate"><div class="num" id="stRate">0%</div><div class="lbl">Tỉ lệ</div></div>
      </div>
      <div class="recent-list" id="stRecent"></div>
    </div>

    <button class="copy-btn" onclick="copyResult()">📋 Copy Dự Đoán</button>
    <button class="copy-btn" onclick="openDetail()" style="background:#FF66FF;">🧠 Chi Tiết 12 Thuật Toán</button>
  </div>

  <div class="api-box">
    <div class="ttl">Endpoints JSON API (LC79)</div>
    <div class="api-row"><span>Dự đoán:</span><a id="lnkPred" href="/api/lc79/hu" target="_blank">/api/lc79/hu</a></div>
    <div class="api-row"><span>Thống kê:</span><a id="lnkTk" href="/api/lc79/hu/thongke" target="_blank">/api/lc79/hu/thongke</a></div>
    <div class="api-row"><span>Lịch sử:</span><a id="lnkHis" href="/api/lc79/hu/history" target="_blank">/api/lc79/hu/history</a></div>
  </div>

  <div class="foot">
    <div><span class="dot"></span>Auto cập nhật mỗi 2 giây</div>
    <div class="credit">👑 {{ credit }}</div>
  </div>
</div>

<div class="modal-overlay" id="detail-modal">
  <div class="modal-box">
    <div class="modal-header">
      <span>🧠 12 Thuật Toán Bỏ Phiếu</span>
      <span class="close-btn" onclick="closeModals()">✕</span>
    </div>
    <div style="overflow-y:auto;flex:1;" id="detailContent"></div>
  </div>
</div>

<div id="toast" class="toast"></div>

<script>
let currentBang = 'hu';
let lastAlgos = [];

function showToast(msg) {
  const t = document.getElementById('toast');
  t.textContent = msg;
  t.classList.add('show');
  setTimeout(() => t.classList.remove('show'), 2400);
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
  document.querySelectorAll('.tab').forEach(t => t.classList.toggle('active', t.dataset.bang === bang));
  const p = document.getElementById('predSide');
  p.className = 'pred-side waiting';
  p.textContent = 'Đang tải...';
  document.getElementById('confWrap').style.display = 'none';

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
  const p = document.getElementById('predSide').textContent;
  const ph = document.getElementById('phienDuDoan').textContent;
  const conf = document.getElementById('confVal').textContent;
  if (p === 'Đang tải...') return;
  const text = `LC79 ${currentBang.toUpperCase()} | Phiên ${ph} | ${p} (${conf})`;
  navigator.clipboard.writeText(text).then(() => showToast('✅ Đã copy: ' + text));
}
function openDetail() {
  document.getElementById('detail-modal').classList.add('active');
  renderDetail();
}
function renderDetail() {
  const el = document.getElementById('detailContent');
  if (!lastAlgos || !lastAlgos.length) {
    el.innerHTML = '<div style="padding:14px;text-align:center;font-weight:800;">Chưa có dữ liệu chi tiết</div>';
    return;
  }
  el.innerHTML = lastAlgos.map((d, i) => {
    const cls = d.vote === 'TÀI' ? 't' : (d.vote === 'XỈU' ? 'x' : '');
    return `
      <div class="detail-item">
        <div>
          <div style="font-weight:900;">${i + 1}. ${d.name}</div>
          <div style="font-size:9px;color:#555;">Trọng số: ${d.weight}%</div>
        </div>
        <span class="d-pred ${cls}">${d.vote}</span>
      </div>`;
  }).join('');
}

async function fetchData() {
  const base = baseUrl(currentBang);
  try {
    const [rPred, rTk] = await Promise.all([
      fetch(base + '?detail=1'),
      fetch(base + '/thongke')
    ]);
    const d = await rPred.json();
    const tk = await rTk.json();
    if (d.success === false) {
      document.getElementById('errorBox').innerHTML = `<div class="err">⚠️ ${d.error || 'Lỗi API LC79'}</div>`;
      return;
    }
    document.getElementById('errorBox').innerHTML = '';
    render(d, tk);
  } catch (e) {
    document.getElementById('errorBox').innerHTML = '<div class="err">⚠️ Mất kết nối máy chủ</div>';
  }
}

function render(d, tk) {
  lastAlgos = d.algos || [];
  const p = document.getElementById('predSide');
  p.textContent = d.du_doan === 'TAI' ? 'TÀI' : 'XỈU';
  p.className = 'pred-side ' + (d.du_doan === 'TAI' ? 'tai' : 'xiu');

  document.getElementById('confWrap').style.display = 'flex';
  document.getElementById('confVal').textContent = d.ti_le + '%';
  document.getElementById('confFill').style.width = d.ti_le + '%';

  document.getElementById('phienDuDoan').textContent = '#' + d['phien du doan'];
  document.getElementById('phienTruoc').textContent = '#' + d.phien;

  const kq = document.getElementById('ketqua');
  kq.textContent = d.ket_qua;
  kq.className = 'v ' + (d.ket_qua === 'TÀI' ? 'tai' : 'xiu');

  document.getElementById('xucxac').textContent = `${d.chi_tiet || '--'} (${d.tong ?? '--'})`;

  const ds = (tk && tk.danh_sach) || [];
  const prevItem = ds.length > 1 ? ds[1] : null;
  const vt = document.getElementById('vantruoc');
  if (prevItem && prevItem['kết quả']) {
    const isOk = prevItem['kết quả'].includes('✅');
    vt.textContent = isOk ? 'ĐÚNG ✅' : 'SAI ❌';
    vt.className = 'v ' + (isOk ? 'ok' : 'bad');
  } else {
    vt.textContent = '--';
    vt.className = 'v';
  }

  const now = new Date();
  document.getElementById('thoigian').textContent = now.toTimeString().split(' ')[0];

  document.getElementById('cauList').innerHTML = (d.cau || '').split('').map(c =>
    `<div class="cau-cell ${c === 'T' ? 't' : 'x'}">${c}</div>`
  ).join('');

  if (tk && typeof tk.dung === 'number') {
    document.getElementById('stTotal').textContent = tk.tong_phien || 0;
    document.getElementById('stWin').textContent = tk.dung;
    document.getElementById('stLoss').textContent = tk.sai;
    document.getElementById('stRate').textContent = tk.ty_le_dung + '%';

    const recentItems = ds.slice(1, 13).reverse();
    document.getElementById('stRecent').innerHTML = recentItems.map(item => {
      const ok = (item['kết quả'] || '').includes('✅');
      return `<div class="recent-cell ${ok ? 'ok' : 'bad'}">${ok ? '✓' : '✕'}</div>`;
    }).join('');
  }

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
    return render_template_string(HTML_TEMPLATE, credit=CREDIT)


def _predict_response(channel: str):
    rows = _fetch(channel, force=(request.args.get("force") == "1"))
    if not rows:
        with _cache_lock:
            reason = _cache[channel].get("last_error")
        msg = f"Không lấy được dữ liệu LC79 {channel.upper()}"
        if reason:
            msg = f"{msg} ({reason})"
        return _json_resp({"success": False, "error": msg}, status=502)
    return _json_resp(_build_predict(rows, include_algos=(request.args.get("detail") == "1")))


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
