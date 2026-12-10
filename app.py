import os
import json
import time
import threading
import math
import requests
from flask import Flask, Response, render_template_string
from datetime import datetime
from typing import Optional

app = Flask(__name__)

# ===== CẤU HÌNH API (GIỮ NGUYÊN TELE68) =====
SOURCE_API_MD5 = [
    "https://wtxmd52.tele68.com/v1/txmd5/sessions?cp=R&cl=R&pf=web&at=897ccdd1391cdbb50091fe7cd3283dd7",
]
SOURCE_API_THUONG = [
    "https://wtx.tele68.com/v1/tx/lite-sessions?cp=R&cl=R&pf=web&at=897ccdd1391cdbb50091fe7cd3283dd7",
]

HISTORY_FILE_MD5 = "history_md5.json"
HISTORY_FILE_THUONG = "history_thuong.json"
CREDIT = "chủ nguồn api @Joyboy36vn"

lock = threading.Lock()
MAX_GLOBAL_HISTORY = 2000

STATE = {
    "thuong": {
        "history": [], "latest": None, "version": 0,
        "error": None, "apis": SOURCE_API_THUONG, "file": HISTORY_FILE_THUONG,
        "name": "BÀN THƯỜNG", "api_idx": 0,
    },
    "md5": {
        "history": [], "latest": None, "version": 0,
        "error": None, "apis": SOURCE_API_MD5, "file": HISTORY_FILE_MD5,
        "name": "BÀN MD5", "api_idx": 0,
    },
}

BROWSER_HEADERS = {
    "User-Agent": "Mozilla/5.0 (Linux; Android 10; K) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Mobile Safari/537.36",
    "Accept": "application/json, text/plain, */*",
    "Referer": "https://tele68.com/",
    "Origin": "https://tele68.com",
}

# ================== 16 THUẬT TOÁN ENSEMBLE (port từ 14 tt cơ bản.txt) ==================
def _opposite(s):
    return "XỈU" if s == "TÀI" else "TÀI"

def _streak(h):
    if not h: return {"side": None, "len": 0}
    side = h[-1]; ln = 1
    for i in range(len(h)-2, -1, -1):
        if h[i] == side: ln += 1
        else: break
    return {"side": side, "len": ln}

def _runs(h):
    r = []
    for s in h:
        if s not in ("TÀI","XỈU"): continue
        if not r or r[-1]["v"] != s: r.append({"v": s, "n": 1})
        else: r[-1]["n"] += 1
    return r

def _wilson(wins, total, z=1.96):
    if total <= 0: return 0.0
    p = wins/total
    denom = 1 + z*z/total
    centre = p + z*z/(2*total)
    margin = z*math.sqrt((p*(1-p)+z*z/(4*total))/total)
    return max(0.0, min(1.0, (centre-margin)/denom))

def _markov(h, order):
    if len(h) < order + 3: return None
    current = "".join(h[-order:])
    cnt = {"TÀI": 0, "XỈU": 0}
    for i in range(len(h)-order):
        state = "".join(h[i:i+order])
        if state == current:
            nxt = h[i+order]
            if nxt in cnt: cnt[nxt] += 1
    total = cnt["TÀI"] + cnt["XỈU"]
    if total < 2: return None
    if cnt["TÀI"] > cnt["XỈU"]:
        return {"pred":"TÀI","conf":_wilson(cnt["TÀI"],total),"reason":f"Markov{order}_TÀI","type":"stat"}
    if cnt["XỈU"] > cnt["TÀI"]:
        return {"pred":"XỈU","conf":_wilson(cnt["XỈU"],total),"reason":f"Markov{order}_XỈU","type":"stat"}
    return None

def tx_a_trend(h):
    n = 5
    if len(h) < n: return None
    r = h[-n:]; tai = r.count("TÀI"); xiu = n - tai
    if tai/n > 0.6: return {"pred":"TÀI","conf":_wilson(tai,n),"reason":"Trend_TÀI","type":"trend"}
    if xiu/n > 0.6: return {"pred":"XỈU","conf":_wilson(xiu,n),"reason":"Trend_XỈU","type":"trend"}
    return None

def tx_a_revert(h):
    n = 8
    if len(h) < n: return None
    r = h[-n:]; tai = r.count("TÀI")
    if tai/n > 0.75: return {"pred":"XỈU","conf":0.65,"reason":"Revert_Over_TÀI","type":"counter"}
    if (n-tai)/n > 0.75: return {"pred":"TÀI","conf":0.65,"reason":"Revert_Over_XỈU","type":"counter"}
    return None

def tx_a_momentum(h):
    if len(h) < 10: return None
    l5 = h[-5:]; p5 = h[-10:-5]
    tl = l5.count("TÀI"); tp = p5.count("TÀI")
    if tl - tp >= 2: return {"pred":"TÀI","conf":0.60,"reason":"Momentum_TÀI","type":"trend"}
    if (5-tl)-(5-tp) >= 2: return {"pred":"XỈU","conf":0.60,"reason":"Momentum_XỈU","type":"trend"}
    return None

def tx_a_markov1(h): return _markov(h,1)
def tx_a_markov2(h): return _markov(h,2)
def tx_a_markov3(h): return _markov(h,3)

def tx_a_stk_follow(h):
    s = _streak(h)
    if s["len"] in (2,3):
        return {"pred":s["side"],"conf":0.55,"reason":f"Streak_Follow_{s['len']}","type":"pattern"}
    return None

def tx_a_stk_break(h):
    s = _streak(h)
    if 4 <= s["len"] < 7:
        return {"pred":_opposite(s["side"]),"conf":0.60+s["len"]*0.02,"reason":f"Streak_Break_{s['len']}","type":"counter"}
    return None

def tx_a_dragon(h):
    s = _streak(h)
    if s["len"] >= 7:
        return {"pred":s["side"],"conf":0.75,"reason":f"Dragon_{s['len']}","type":"pattern"}
    return None

def tx_a_pingpong(h):
    if len(h) < 6: return None
    r = h[-6:]
    if all(r[i] != r[i-1] for i in range(1,6)):
        return {"pred":_opposite(r[-1]),"conf":0.70,"reason":"PingPong","type":"pattern"}
    return None

def tx_a_pattern46(h):
    if len(h) < 4: return None
    tail = "".join(h[-3:])
    if tail == "TÀITÀIXỈU": return {"pred":"XỈU","conf":0.65,"reason":"Pattern_2_2","type":"pattern"}
    if tail == "XỈUXỈUTÀI": return {"pred":"TÀI","conf":0.65,"reason":"Pattern_2_2","type":"pattern"}
    return None

def tx_a_hotzone(h):
    if len(h) < 8: return None
    l4 = h[-4:].count("TÀI")/4
    p4 = h[-8:-4].count("TÀI")/4
    if l4 - p4 > 0.25 and l4 >= 0.6:
        return {"pred":"TÀI","conf":0.65,"reason":"Hotzone_TÀI","type":"stat"}
    if (1-l4)-(1-p4) > 0.25 and (1-l4) >= 0.6:
        return {"pred":"XỈU","conf":0.65,"reason":"Hotzone_XỈU","type":"stat"}
    return None

def tx_a_runlen(h):
    if len(h) < 10: return None
    streaks = []; cur = 1
    for i in range(1, len(h)):
        if h[i] == h[i-1]: cur += 1
        else: streaks.append(cur); cur = 1
    streaks.append(cur)
    avg = sum(streaks)/len(streaks) if streaks else 1
    cl = _streak(h)["len"]
    if cl >= avg*2:
        return {"pred":_opposite(h[-1]),"conf":0.65,"reason":"RunLen_Break","type":"counter"}
    return None

def tx_a_bayesian(h):
    if len(h) < 5: return None
    wt = wx = 0.0
    for i, res in enumerate(h):
        w = math.pow(1.08, i)
        if res == "TÀI": wt += w
        else: wx += w
    total = wt + wx
    p = wt/total
    if p > 0.54: return {"pred":"TÀI","conf":p,"reason":"Bayesian_TÀI","type":"stat"}
    if p < 0.46: return {"pred":"XỈU","conf":1-p,"reason":"Bayesian_XỈU","type":"stat"}
    return None

def tx_a_cycle(h):
    runs = _runs(h)
    if len(runs) < 5: return None
    closed = runs[:-1]; cur = runs[-1]; best = None
    for L in range(1, 5):
        if len(closed) < L*2: continue
        pat = [closed[i]["n"] for i in range(len(closed)-L, len(closed))]
        if L == 1: pat = [pat[0], pat[0]]
        reps = 1; idx = len(closed)-L-1; p = L-1
        while idx >= 0:
            if closed[idx]["n"] != pat[p]: break
            idx -= 1; p -= 1
            if p < 0: p = L-1; reps += 1
        if reps < 2: continue
        next_len = pat[0]
        expect_side = _opposite(closed[-1]["v"])
        if cur["v"] != expect_side: continue
        if cur["n"] < next_len:
            cand = {"pred":cur["v"],"conf":0.60+min(0.12,reps*0.02),"reason":f"Cycle_L{L}_x{reps}_fill","type":"pattern"}
        else:
            cand = {"pred":_opposite(cur["v"]),"conf":0.62+min(0.12,reps*0.02),"reason":f"Cycle_L{L}_x{reps}","type":"pattern"}
        if best is None or cand["conf"] > best["conf"]: best = cand
    return best

def tx_a_maj7(h):
    if len(h) < 7: return None
    r = h[-7:]; tai = r.count("TÀI")
    if tai >= 5: return {"pred":"TÀI","conf":0.58+(tai-5)*0.04,"reason":"Maj7_TÀI","type":"trend"}
    if tai <= 2: return {"pred":"XỈU","conf":0.58+(2-tai)*0.04,"reason":"Maj7_XỈU","type":"trend"}
    return None

TX_ALGO_FUNCS = [
    tx_a_trend, tx_a_revert, tx_a_momentum,
    tx_a_markov1, tx_a_markov2, tx_a_markov3,
    tx_a_stk_follow, tx_a_stk_break, tx_a_dragon,
    tx_a_pingpong, tx_a_pattern46,
    tx_a_hotzone, tx_a_runlen, tx_a_bayesian,
    tx_a_cycle, tx_a_maj7,
]

TX_WEIGHTS = {"pattern":1.15, "stat":1.0, "counter":0.95, "trend":0.88}

def prediction(history):
    """Trả về dict tương thích với code cũ: {side, conf, detail, ...}"""
    if not history or len(history) < 8:
        return {"side": "Đang chờ", "conf": 0, "detail": {}}

    # history truyền vào là list dict {side: "Tài"/"Xỉu"} → convert sang TÀI/XỈU
    seq = []
    for h in history:
        s = h.get("side") if isinstance(h, dict) else h
        if s == "Tài": seq.append("TÀI")
        elif s == "Xỉu": seq.append("XỈU")

    if len(seq) < 5:
        return {"side": "Đang chờ", "conf": 0, "detail": {}}

    details = []
    score = {"TÀI": 0.0, "XỈU": 0.0}
    votes = {"TÀI": 0, "XỈU": 0}

    for fn in TX_ALGO_FUNCS:
        try:
            res = fn(seq)
        except Exception:
            continue
        if not res: continue
        pred = res.get("pred")
        if pred not in ("TÀI","XỈU"): continue
        w = TX_WEIGHTS.get(res.get("type","stat"), 1.0)
        c = float(res.get("conf",0.0)) * w
        score[pred] += c
        votes[pred] += 1
        details.append({
            "fn": fn.__name__, "pred": pred,
            "conf": round(c,4), "reason": res.get("reason"), "type": res.get("type"),
        })

    total = score["TÀI"] + score["XỈU"]
    if total <= 0:
        return {"side": "Đang chờ", "conf": 0, "detail": {}}

    if score["TÀI"] >= score["XỈU"]:
        final_pred = "TÀI"; final_conf = score["TÀI"]/total
    else:
        final_pred = "XỈU"; final_conf = score["XỈU"]/total

    # Convert về "Tài"/"Xỉu" cho tương thích
    side_vn = "Tài" if final_pred == "TÀI" else "Xỉu"

    return {
        "side": side_vn,
        "conf": round(final_conf * 100, 1),
        "detail": {
            "score": {k: round(v,4) for k,v in score.items()},
            "votes": votes,
            "algos": details,
            "n_algos": len(details),
        },
    }

# ================== FETCH + FALLBACK (GIỮ NGUYÊN) ==================
def fetch_and_update(bang):
    st = STATE[bang]
    with lock:
        apis = st["apis"]
        for attempt in range(len(apis)):
            idx = (st["api_idx"] + attempt) % len(apis)
            try:
                url = f"{apis[idx]}&_t={int(time.time() * 1000)}"
                r = requests.get(url, headers=BROWSER_HEADERS, timeout=10)
                if r.status_code != 200: continue
                data = r.json()
                if "list" not in data: continue

                sessions = []
                for s in data.get("list", []):
                    res = (s.get("resultTruyenThong") or "").upper()
                    if res in ("TAI", "XIU"):
                        sessions.append({
                            "session": s.get("id"), "dice": s.get("dices", []),
                            "total": s.get("point", 0), "side": "Tài" if res == "TAI" else "Xỉu",
                        })
                sessions.sort(key=lambda x: x["session"] or 0)
                if not sessions: continue

                st["error"] = None
                st["api_idx"] = idx
                st["history"] = sessions[-MAX_GLOBAL_HISTORY:]
                newest = sessions[-1]

                if not st["latest"] or st["latest"]["session"] != newest["session"]:
                    pred = prediction(st["history"])
                    if pred["side"] in ("Tài", "Xỉu"):
                        st["latest"] = {
                            "session": newest["session"], "predict_for_session": newest["session"] + 1,
                            "du_doan": "TAI" if pred["side"] == "Tài" else "XIU", "side": pred["side"],
                            "do_tin_cay": pred["conf"], "detail": pred["detail"],
                            "last_result": newest["side"], "last_dice": newest["dice"], "last_total": newest["total"],
                            "history_seq": [h["side"] for h in st["history"][-20:]],
                            "thoi_gian": datetime.now().strftime("%H:%M:%S • %d/%m/%Y"),
                        }
                        st["version"] += 1

                        hist = []
                        if os.path.exists(st["file"]):
                            try:
                                with open(st["file"], "r", encoding="utf-8") as f: hist = json.load(f)
                            except: pass
                        if not any(h.get("phien") == newest["session"] for h in hist):
                            hist.append({
                                "phien": newest["session"], "du_doan": st["latest"]["du_doan"],
                                "ket_qua_phien": newest["side"],
                            })
                            with open(st["file"], "w", encoding="utf-8") as f:
                                json.dump(hist, f, ensure_ascii=False, indent=2)
                return True
            except Exception:
                continue
        st["error"] = "Tất cả API đều lỗi"
        return False

def realtime_worker():
    while True:
        try:
            fetch_and_update("thuong")
            fetch_and_update("md5")
        except Exception:
            pass
        time.sleep(0.5)

@app.after_request
def add_headers(resp):
    resp.headers["Access-Control-Allow-Origin"] = "*"
    return resp

# ================== HELPERS ==================
def _stats(bang):
    st = STATE[bang]
    hist = []
    if os.path.exists(st["file"]):
        try:
            with open(st["file"], "r", encoding="utf-8") as f: hist = json.load(f)
        except: pass
    win = loss = 0
    streak_type = None; streak_len = 0
    results = []
    for i in range(len(hist) - 1):
        cur = hist[i]; nxt = hist[i+1]
        if nxt.get("phien") == (cur.get("phien") or 0) + 1:
            predicted = cur.get("du_doan")
            actual = "TAI" if nxt.get("ket_qua_phien") == "Tài" else "XIU"
            ok = (predicted == actual)
            results.append(ok)
            if ok:
                win += 1
                if streak_type in (None, True): streak_type = True; streak_len += 1
                else: streak_type = True; streak_len = 1
            else:
                loss += 1
                if streak_type in (None, False): streak_type = False; streak_len += 1
                else: streak_type = False; streak_len = 1
    total = win + loss
    rate = round(win / total * 100, 1) if total else 0
    return {
        "win": win, "loss": loss, "total": total, "rate": rate,
        "streak_type": "win" if streak_type else ("loss" if streak_type is False else None),
        "streak_len": streak_len,
        "recent": results[-10:],
    }

def _build_response(bang):
    st = STATE[bang]
    fetch_and_update(bang)
    if not st["latest"]:
        return {"status": "waiting", "bang": st["name"], "message": "Đang chờ dữ liệu..."}
    p = st["latest"]
    dice_list = p.get("last_dice", [])
    chi_tiet_str = "-".join(map(str, dice_list)) if dice_list else "N/A"
    history_seq = p.get("history_seq", [])
    cau_str = "".join("T" if s == "Tài" else "X" for s in history_seq)

    prev_status = "N/A"
    if os.path.exists(st["file"]):
        try:
            with open(st["file"], "r", encoding="utf-8") as f: hist = json.load(f)
            if len(hist) >= 1:
                last_record = hist[-1]
                if last_record.get("phien") == p["session"]:
                    prev_status = "ĐÚNG" if last_record.get("du_doan") == ("TAI" if p["last_result"] == "Tài" else "XIU") else "SAI"
        except Exception: pass

    return {
        "status": "ok", "bang": st["name"], "phien": p["predict_for_session"],
        "ket_qua": "TÀI" if p["last_result"] == "Tài" else "XỈU", "chi_tiet": chi_tiet_str,
        "tong": p["last_total"], "du_doan": p["du_doan"], "ti_le": round(p["do_tin_cay"], 1),
        "cau": cau_str, "van_truoc": prev_status, "thoi_gian": p["thoi_gian"],
        "credit": CREDIT, "version": p["session"], "stats": _stats(bang), "error": st["error"],
        "detail": p.get("detail", {}),
    }

# ================== ROUTES API ==================
@app.route("/dudoan")
def dudoan_thuong():
    return Response(json.dumps(_build_response("thuong"), ensure_ascii=False, indent=2), mimetype="application/json; charset=utf-8")

@app.route("/dudoan/md5")
def dudoan_md5():
    return Response(json.dumps(_build_response("md5"), ensure_ascii=False, indent=2), mimetype="application/json; charset=utf-8")

# ================== PWA ==================
@app.route("/manifest.json")
def manifest():
    return Response(json.dumps({
        "name": "Tài Xỉu AI", "short_name": "TX AI", "start_url": "/",
        "display": "standalone", "background_color": "#F0F0F0", "theme_color": "#F0F0F0",
        "icons": [{"src": "data:image/svg+xml,<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 100 100'><text y='.9em' font-size='90'>🎲</text></svg>", "sizes": "192x192", "type": "image/svg+xml"}]
    }), mimetype="application/json")

@app.route("/sw.js")
def sw():
    return Response("self.addEventListener('fetch', function(e) {});", mimetype="application/javascript")

# ================== GIAO DIỆN NEO BRUTALISM ==================
HTML_TEMPLATE = r"""
<!DOCTYPE html>
<html lang="vi">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0, maximum-scale=1.0, user-scalable=no">
<title>Tài Xỉu AI • Neo Brutalism</title>
<meta name="theme-color" content="#F0F0F0">
<link rel="manifest" href="/manifest.json">
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Mono:wght@700&display=swap');
*{box-sizing:border-box;margin:0;padding:0;font-family:'Space Mono','Courier New',monospace;user-select:none;-webkit-user-select:none;}
html,body{width:100%;height:100%;overflow-x:hidden;background:#F0F0F0;}
body{padding:16px 12px 40px;display:flex;justify-content:center;}

.wrap{width:100%;max-width:480px;}

/* HEADER */
.brand{text-align:center;margin-bottom:14px;}
.brand h1{font-size:22px;font-weight:900;letter-spacing:2px;text-transform:uppercase;background:#FFFF00;display:inline-block;padding:6px 14px;border:3px solid #000;box-shadow:4px 4px 0 #000;}
.brand p{font-size:10px;color:#555;margin-top:8px;font-weight:700;letter-spacing:1px;text-transform:uppercase;}

/* TABS */
.tabs{display:flex;gap:0;margin-bottom:14px;border:3px solid #000;box-shadow:4px 4px 0 #000;}
.tab{flex:1;padding:12px 10px;text-align:center;font-size:12px;font-weight:900;letter-spacing:.5px;cursor:pointer;color:#000;background:#FFF;text-transform:uppercase;transition:.15s;}
.tab.active{background:#00FF00;}
.tab+.tab{border-left:3px solid #000;}

/* CARD */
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
.streak-badge{display:inline-flex;align-items:center;gap:6px;padding:4px 10px;font-size:10px;font-weight:900;border:2px solid #000;margin-bottom:6px;}
.streak-badge.win{background:#00FF00;}
.streak-badge.loss{background:#FF5555;}
.recent-list{display:flex;gap:3px;flex-wrap:wrap;margin-top:4px;}
.recent-cell{width:22px;height:22px;display:flex;align-items:center;justify-content:center;font-size:10px;font-weight:900;border:2px solid #000;}
.recent-cell.ok{background:#00FF00;}
.recent-cell.bad{background:#FF5555;}

.copy-btn{display:flex;align-items:center;justify-content:center;gap:8px;width:100%;margin-top:14px;padding:11px;background:#FFFF00;border:3px solid #000;color:#000;font-weight:900;font-size:13px;cursor:pointer;box-shadow:4px 4px 0 #000;text-transform:uppercase;}
.copy-btn:active{transform:translate(4px,4px);box-shadow:0 0 0 #000;}

.err{background:#FF5555;border:3px solid #000;color:#000;padding:10px 14px;font-size:12px;margin-bottom:12px;font-weight:900;box-shadow:4px 4px 0 #000;text-transform:uppercase;}
.foot{text-align:center;font-size:11px;color:#555;margin-top:14px;font-weight:700;}
.dot{display:inline-block;width:8px;height:8px;background:#00AA00;border:2px solid #000;margin-right:6px;vertical-align:middle;}
.credit{margin-top:8px;font-size:11px;color:#000;font-weight:900;background:#FFFF00;display:inline-block;padding:3px 10px;border:2px solid #000;box-shadow:2px 2px 0 #000;}

.toast{position:fixed;bottom:24px;left:50%;transform:translateX(-50%) translateY(80px);background:#000;color:#FFFF00;padding:12px 20px;border:3px solid #FFFF00;font-size:13px;font-weight:900;box-shadow:4px 4px 0 #FFFF00;opacity:0;transition:.3s;z-index:9999;pointer-events:none;text-transform:uppercase;max-width:90%;}
.toast.show{opacity:1;transform:translateX(-50%) translateY(0);}

/* MENU MODAL */
.modal-overlay{position:fixed;inset:0;background:rgba(0,0,0,.85);z-index:10001;display:none;justify-content:center;align-items:center;padding:14px;}
.modal-overlay.active{display:flex;}
.modal-box{width:100%;max-width:480px;background:#FFF;border:4px solid #000;padding:16px;box-shadow:8px 8px 0 #FF00FF;max-height:85vh;display:flex;flex-direction:column;}
.modal-header{display:flex;justify-content:space-between;align-items:center;font-weight:900;font-size:15px;text-transform:uppercase;margin-bottom:12px;border-bottom:3px solid #000;padding-bottom:8px;}
.close-btn{cursor:pointer;font-size:22px;font-weight:900;}
.close-btn:hover{color:#FF00FF;}

.detail-item{padding:7px 4px;border-bottom:1px dashed #000;display:flex;justify-content:space-between;align-items:center;font-size:11px;font-weight:800;}
.detail-item:last-child{border-bottom:none;}
.d-pred{padding:2px 6px;border:2px solid #000;font-size:10px;font-weight:900;}
.d-pred.t{background:#FF5555;}
.d-pred.x{background:#55AAFF;}
.d-type{font-size:9px;color:#555;font-weight:700;}
</style>
</head>
<body>
<div class="wrap">

  <div class="brand">
    <h1>🎲 TÀI XỈU AI</h1>
    <p>Neo Brutalism Edition</p>
  </div>

  <div class="tabs">
    <div class="tab active" data-bang="thuong" onclick="switchTab('thuong')">🎯 THƯỜNG</div>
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
      <div class="info"><div class="k">Phiên</div><div class="v" id="phien">--</div></div>
      <div class="info"><div class="k">Kết quả trước</div><div class="v" id="ketqua">--</div></div>
      <div class="info"><div class="k">Xúc xắc</div><div class="v" id="xucxac">--</div></div>
      <div class="info"><div class="k">Tổng điểm</div><div class="v" id="tong">--</div></div>
      <div class="info"><div class="k">Ván trước</div><div class="v" id="vantruoc">--</div></div>
      <div class="info"><div class="k">Cập nhật</div><div class="v small" id="thoigian">--</div></div>
    </div>

    <div class="cau-box">
      <div class="cau-title">CẦU 20 PHIÊN</div>
      <div class="cau-list" id="cauList"></div>
    </div>

    <div class="stats-box">
      <div class="stats-title">THỐNG KÊ</div>
      <div class="stats-row">
        <div class="stat-pill win"><div class="num" id="stWin">0</div><div class="lbl">Thắng</div></div>
        <div class="stat-pill loss"><div class="num" id="stLoss">0</div><div class="lbl">Thua</div></div>
        <div class="stat-pill rate"><div class="num" id="stRate">0%</div><div class="lbl">Tỉ lệ</div></div>
      </div>
      <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:6px;">
        <div id="stStreak" class="streak-badge" style="display:none"></div>
        <div class="recent-list" id="stRecent"></div>
      </div>
    </div>

    <button class="copy-btn" onclick="copyResult()">📋 Copy Kết Quả</button>
    <button class="copy-btn" onclick="openDetail()" style="background:#FF00FF;margin-top:8px;">🧠 Chi Tiết AI</button>
  </div>

  <div class="foot">
    <div><span class="dot"></span>Auto 1s</div>
    <div class="credit" id="credit"></div>
  </div>
</div>

<div class="modal-overlay" id="detail-modal">
  <div class="modal-box">
    <div class="modal-header">
      <span>🧠 Chi Tiết AI</span>
      <span class="close-btn" onclick="closeModals()">✕</span>
    </div>
    <div style="overflow-y:auto;flex:1;" id="detailContent"></div>
  </div>
</div>

<div id="toast" class="toast"></div>

<script>
let currentBang = 'thuong';
let lastPhiens = {'thuong': null, 'md5': null};

function showToast(msg) {
  const t = document.getElementById('toast');
  t.textContent = msg;
  t.classList.add('show');
  setTimeout(() => t.classList.remove('show'), 2500);
}
function closeModals() {
  document.querySelectorAll('.modal-overlay').forEach(m => m.classList.remove('active'));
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
  const ph = document.getElementById('phien').textContent;
  const conf = document.getElementById('confVal').textContent;
  if (p === 'Đang tải...' || p === 'Đang chờ...') return;
  const text = `Phiên ${ph} | ${p} | Tin cậy: ${conf} | Bàn: ${currentBang.toUpperCase()}`;
  navigator.clipboard.writeText(text).then(() => showToast('✅ Đã copy: ' + text));
}

let lastDetail = null;
function openDetail() {
  document.getElementById('detail-modal').classList.add('active');
  renderDetail();
}
function renderDetail() {
  const el = document.getElementById('detailContent');
  if (!lastDetail || !lastDetail.detail) {
    el.innerHTML = '<div style="padding:14px;text-align:center;font-weight:800;">Chưa có dữ liệu chi tiết</div>';
    return;
  }
  const det = lastDetail.detail;
  const algos = det.algos || [];
  const score = det.score || {};
  const votes = det.votes || {};

  let html = `
    <div style="padding:10px;background:#FFFF00;border:2px solid #000;margin-bottom:10px;box-shadow:2px 2px 0 #000;">
      <div style="font-weight:900;font-size:12px;text-transform:uppercase;">KẾT QUẢ ENSEMBLE</div>
      <div style="margin-top:6px;font-size:11px;font-weight:800;">
        Score: TÀI ${(score['TÀI']||0).toFixed(2)} | XỈU ${(score['XỈU']||0).toFixed(2)}
      </div>
      <div style="margin-top:4px;font-size:11px;font-weight:800;">
        Votes: TÀI ${votes['TÀI']||0} | XỈU ${votes['XỈU']||0}
      </div>
    </div>
    <div style="font-weight:900;font-size:11px;margin-bottom:6px;">CHI TIẾT ${algos.length} THUẬT TOÁN</div>`;

  algos.forEach((d, i) => {
    const cls = d.pred === 'TÀI' ? 't' : 'x';
    html += `
      <div class="detail-item">
        <div style="flex:1;">
          <div style="font-weight:900;font-size:11px;">${i+1}. ${d.fn || ''}</div>
          <div class="d-type">${d.reason || ''} · ${d.type || ''}</div>
        </div>
        <div style="text-align:right;">
          <span class="d-pred ${cls}">${d.pred}</span>
          <div style="font-size:9px;color:#555;margin-top:2px;">${(d.conf||0).toFixed(3)}</div>
        </div>
      </div>`;
  });

  el.innerHTML = html;
}

async function fetchData() {
  const url = currentBang === 'md5' ? '/dudoan/md5' : '/dudoan';
  try {
    const r = await fetch(url);
    const d = await r.json();
    render(d);
  } catch(e) {
    document.getElementById('errorBox').innerHTML = '<div class="err">⚠️ Không kết nối server</div>';
  }
}

function render(d) {
  document.getElementById('errorBox').innerHTML = d.error ? `<div class="err">⚠️ ${d.error}</div>` : '';

  if (d.status !== 'ok') {
    const p = document.getElementById('predSide');
    p.className = 'pred-side waiting';
    p.textContent = d.message || 'Đang chờ dữ liệu...';
    return;
  }
  lastDetail = d;

  if (lastPhiens[currentBang] !== null && lastPhiens[currentBang] !== d.phien) {
    if (d.van_truoc === 'ĐÚNG') showToast('🎉 Ván trước ĐÚNG!');
  }
  lastPhiens[currentBang] = d.phien;

  const p = document.getElementById('predSide');
  p.textContent = d.du_doan === 'TAI' ? 'TÀI' : 'XỈU';
  p.className = 'pred-side ' + (d.du_doan === 'TAI' ? 'tai' : 'xiu');

  document.getElementById('confWrap').style.display = 'flex';
  document.getElementById('confVal').textContent = d.ti_le + '%';
  document.getElementById('confFill').style.width = d.ti_le + '%';

  document.getElementById('phien').textContent = '#' + d.phien;
  const kq = document.getElementById('ketqua');
  kq.textContent = d.ket_qua;
  kq.className = 'v ' + (d.ket_qua === 'TÀI' ? 'tai' : 'xiu');

  document.getElementById('xucxac').textContent = d.chi_tiet;
  document.getElementById('tong').textContent = d.tong;

  const vt = document.getElementById('vantruoc');
  vt.textContent = d.van_truoc;
  vt.className = 'v ' + (d.van_truoc === 'ĐÚNG' ? 'ok' : (d.van_truoc === 'SAI' ? 'bad' : ''));

  document.getElementById('thoigian').textContent = (d.thoi_gian || '--').split(' • ')[0];
  document.getElementById('credit').textContent = '👑 ' + (d.credit || '');

  document.getElementById('cauList').innerHTML = (d.cau || '').split('').map(c =>
    `<div class="cau-cell ${c === 'T' ? 't' : 'x'}">${c}</div>`
  ).join('');

  if (d.stats) {
    document.getElementById('stWin').textContent = d.stats.win || 0;
    document.getElementById('stLoss').textContent = d.stats.loss || 0;
    document.getElementById('stRate').textContent = (d.stats.rate || 0) + '%';

    const stStreak = document.getElementById('stStreak');
    if (d.stats.streak_type && d.stats.streak_len > 0) {
      stStreak.style.display = 'inline-flex';
      stStreak.className = `streak-badge ${d.stats.streak_type}`;
      stStreak.textContent = d.stats.streak_type === 'win'
        ? `🔥 Thắng ${d.stats.streak_len}`
        : `❄️ Thua ${d.stats.streak_len}`;
    } else {
      stStreak.style.display = 'none';
    }

    document.getElementById('stRecent').innerHTML = (d.stats.recent || []).map(r =>
      `<div class="recent-cell ${r ? 'ok' : 'bad'}">${r ? '✓' : '✕'}</div>`
    ).join('');
  }

  if (document.getElementById('detail-modal').classList.contains('active')) renderDetail();
}

if ('serviceWorker' in navigator) {
  window.addEventListener('load', () => navigator.serviceWorker.register('/sw.js').catch(()=>{}));
}

fetchData();
setInterval(fetchData, 1000);
</script>
</body>
</html>
"""

@app.route("/")
def home():
    return render_template_string(HTML_TEMPLATE)

if __name__ == "__main__":
    threading.Thread(target=realtime_worker, daemon=True).start()
    port = int(os.environ.get("PORT", 10000))
    app.run(host="0.0.0.0", port=port, threaded=True)
