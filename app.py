# -*- coding: utf-8 -*-
"""
LC79 Hu + MD5 API & Giao dien Neo Brutalism
Thuat toan: 12-Algo Fast-Decay Precision (FDA / FDI)
"""

import json
import logging
import os
import re
import threading
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import requests
from flask import Flask, Response, render_template_string, request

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

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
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
        "name": "Tai Xiu AI • LC79",
        "short_name": "LC79 AI",
        "start_url": "/",
        "display": "standalone",
        "background_color": "#F0F0F0",
        "theme_color": "#F0F0F0",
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
    return 1 if _ema_fast_decay(bits, 5)[-1] > _ema_fast_decay(bits, 15)[-1] else -1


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
    ("Markov Bac 1", algo_1_markov),
    ("EMA Nhanh/Cham", algo_2_ema),
    ("RSI 14", algo_3_rsi),
    ("Be Bet (Streak)", algo_4_streak),
    ("Chan Le 6 Phien", algo_5_parity),
    ("Do Doc (Slope)", algo_6_slope),
    ("Bien Dong (Std)", algo_7_volatility),
    ("Mode 20 Phien", algo_8_mode),
    ("Phan Vi (Quantile)", algo_9_quantile),
    ("Dong Luong (Momentum)", algo_10_momentum),
    ("Ty Le Dao (Ratio)", algo_11_ratio),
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
            "vote": "TAI" if v > 0 else ("XIU" if v < 0 else "HOA"),
            "weight": round(float(w[idx]) * 100.0, 2),
        })

    return (pred, round(min(max(conf, 0.0), 0.99) * 100.0, 1), details)


_cache: Dict[str, Dict[str, Any]] = {
    "hu": {"rows": [], "by_id": {}, "ts": 0.0, "last_error": None, "last_raw_preview": None},
    "md5": {"rows": [], "by_id": {}, "ts": 0.0, "last_error": None, "last_raw_preview": None},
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
    if isinstance(payload, str):
        try:
            payload = json.loads(payload)
        except Exception:
            return []

    candidate_dicts: List[Dict[str, Any]] = []

    if isinstance(payload, list):
        for x in payload:
            if isinstance(x, dict):
                candidate_dicts.append(x)
    elif isinstance(payload, dict):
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

    last_err = "Upstream trong"
    for base_url in urls:
        for attempt in range(1, HTTP_RETRIES + 1):
            try:
                try:
                    resp = _http.get(_with_cache_buster(base_url), headers=BROWSER_HEADERS, timeout=HTTP_TIMEOUT)
                    resp.raise_for_status()
                except requests.exceptions.SSLError:
                    resp = _http.get(_with_cache_buster(base_url), headers=BROWSER_HEADERS, timeout=HTTP_TIMEOUT, verify=False)
                    resp.raise_for_status()
                raw_txt = resp.text
                try:
                    payload = resp.json()
                except Exception:
                    payload = json.loads(raw_txt)
                fresh_rows = _extract_rows(payload)
                with _cache_lock:
                    _cache[channel]["last_raw_preview"] = raw_txt[:1500]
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
                last_err = "Khong parse duoc phien hop le tu upstream"
            except Exception as exc:
                last_err = f"{type(exc).__name__}: {exc}"
                log.warning("[lc79:%s] url attempt %d failed: %s", channel, attempt, last_err)
                if attempt < HTTP_RETRIES:
                    time.sleep(0.5 * attempt)

    with _cache_lock:
        _cache[channel]["last_error"] = last_err
        return list(_cache[channel]["rows"]) if _cache[channel]["rows"] else None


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
    warmup = 1 if len(seq) < 10 else min(15, max(5, len(seq) // 3))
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


@app.route("/api/lc79/<channel>/debug", methods=["GET"])
def get_debug(channel: str):
    ch = "md5" if channel.lower() == "md5" else "hu"
    rows = _fetch(ch, force=(request.args.get("force") == "1"))
    with _cache_lock:
        slot = dict(_cache[ch])
    return _json_resp({
        "channel": ch,
        "upstreams": LC79_HU_UPSTREAM if ch == "hu" else LC79_MD5_UPSTREAM,
        "count": len(rows or []),
        "last_error": slot.get("last_error"),
        "last_raw_preview": slot.get("last_raw_preview"),
        "latest_5": (rows or [])[-5:],
    })


def _predict_response(channel: str):
    rows = _fetch(channel, force=(request.args.get("force") == "1"))
    if not rows:
        with _cache_lock:
            reason = _cache[channel].get("last_error")
        msg = f"Khong lay duoc du lieu LC79 {channel.upper()}"
        if reason:
            msg = f"{msg} ({reason})"
        return _json_resp({"success": False, "error": msg}, status=502)
    return _json_resp(_build_predict(rows, include_algos=(request.args.get("detail") == "1")))


def _thongke_response(channel: str):
    rows = _fetch(channel, force=(request.args.get("force") == "1"))
    if not rows:
        return _json_resp({"success": False, "error": f"Khong lay duoc du lieu LC79 {channel.upper()}"}, status=502)
    pred_now = _build_predict(rows)
    return _json_resp(_build_thongke(rows, pred_now))


def _history_response(channel: str):
    rows = _fetch(channel, force=(request.args.get("force") == "1"))
    if not rows:
        return _json_resp({"success": False, "error": f"Khong lay duoc du lieu LC79 {channel.upper()}"}, status=502)
    return _json_resp(_build_history(rows, request.args.get("limit")))


def _bundle_response(channel: str):
    rows = _fetch(channel, force=(request.args.get("force") == "1"))
    if not rows:
        with _cache_lock:
            reason = _cache[channel].get("last_error")
        msg = f"Khong lay duoc du lieu LC79 {channel.upper()}"
        if reason:
            msg = f"{msg} ({reason})"
        return _json_resp({"success": False, "error": msg}, status=502)
    pred = _build_predict(rows, include_algos=(request.args.get("detail") == "1"))
    tk = _build_thongke(rows, pred)
    hist = _build_history(rows, request.args.get("limit"))
    return _json_resp({
        "success": True,
        "channel": channel,
        "history": hist,
        "du_doan": pred,
        "thongke": tk,
    })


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


@app.route("/api/lc79/hu/all", methods=["GET"])
@app.route("/api/hu/all", methods=["GET"])
def get_lc79_hu_all():
    return _bundle_response("hu")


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


@app.route("/api/lc79/md5/all", methods=["GET"])
@app.route("/api/md5/all", methods=["GET"])
def get_lc79_md5_all():
    return _bundle_response("md5")


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=False, threaded=True)
