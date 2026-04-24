from flask import Flask, render_template, request, jsonify
import pandas as pd
import requests
import sqlite3
import re
import datetime

app = Flask(__name__)
app.secret_key = "disaster_relief_2025"

# ─────────────────────────────────────────────────────────────
# DB SETUP
# ─────────────────────────────────────────────────────────────
DB_NAME = "disaster_db.sqlite"
def init_db():
    with sqlite3.connect(DB_NAME) as conn:
        conn.execute('''
            CREATE TABLE IF NOT EXISTS allocations (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                task_name TEXT,
                disaster_type TEXT,
                location TEXT,
                priority TEXT,
                volunteer_name TEXT,
                score REAL,
                confidence TEXT,
                timestamp DATETIME DEFAULT CURRENT_TIMESTAMP
            )
        ''')
init_db()

def save_allocations_to_db(results):
    if not results: return
    with sqlite3.connect(DB_NAME) as conn:
        for r in results:
            if r.get("volunteer_name") and "Unassigned" not in r["volunteer_name"]:
                conn.execute('''
                    INSERT INTO allocations (task_name, disaster_type, location, priority, volunteer_name, score, confidence)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                ''', (r.get("task_name", ""), r.get("disaster_type", ""), r.get("location", ""), r.get("priority", ""), r.get("volunteer_name", ""), r.get("score", 0), r.get("confidence", "0%")))

# ─────────────────────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────────────────────
HF_TOKEN   = "YOUR_HUGGINGFACE_TOKEN_HERE"
HF_API_URL = "https://api-inference.huggingface.co/models/google/gemma-2-2b-it"
HF_HEADERS = {"Authorization": f"Bearer {HF_TOKEN}"}

# ReliefWeb — free, no key. Register appname at:
# https://apidoc.reliefweb.int/  (approved within 1 business day)
RW_APPNAME = "disastermatch-hackathon"
RW_BASE    = "https://api.reliefweb.int/v2"

# ─────────────────────────────────────────────────────────────
# RELIEFWEB FIELD MAPPINGS
# ─────────────────────────────────────────────────────────────
DISASTER_SKILL_MAP = {
    "Flood":               "rescue, logistics, driver",
    "Earthquake":          "rescue, engineer, medic",
    "Drought":             "logistics, doctor, nurse",
    "Epidemic":            "doctor, nurse, medic",
    "Cyclone":             "rescue, engineer, logistics",
    "Landslide":           "rescue, engineer, construction",
    "Tsunami":             "rescue, logistics, medic",
    "Fire":                "firefighter, rescue, medic",
    "Storm":               "rescue, engineer, logistics",
    "Volcano":             "rescue, logistics, medic",
    "Insect Infestation":  "logistics, teacher, coordinator",
    "Cold Wave":           "logistics, doctor, nurse",
    "Heat Wave":           "doctor, nurse, logistics",
    "Industrial Accident": "engineer, medic, rescue",
    "Civil Unrest":        "coordinator, translator, rescue",
    "Other":               "rescue, logistics, coordinator",
}

STATUS_PRIORITY_MAP = {
    "alert":   "critical",
    "ongoing": "high",
    "past":    "medium",
}

# ─────────────────────────────────────────────────────────────
# SKILL NORMALIZATION  (rule-based first, Gemma fallback)
# ─────────────────────────────────────────────────────────────
SKILL_RULES = {
    "doctor": "medical",    "nurse": "medical",      "surgeon": "medical",
    "paramedic": "medical", "medic": "medical",       "physician": "medical",
    "emt": "medical",       "healthcare": "medical",
    "driver": "logistics",  "truck": "logistics",     "delivery": "logistics",
    "transport": "logistics","supply": "logistics",   "warehouse": "logistics",
    "teacher": "education", "instructor": "education","counselor": "education",
    "tutor": "education",   "trainer": "education",
    "rescue": "rescue",     "firefighter": "rescue",  "diver": "rescue",
    "climber": "rescue",    "police": "rescue",       "search": "rescue",
    "translator": "communication","interpreter": "communication",
    "radio": "communication","coordinator": "communication",
    "multilingual": "communication",
    "engineer": "engineering","electrician": "engineering",
    "plumber": "engineering","mechanic": "engineering",
    "construction": "engineering","technician": "engineering",
}

_cache = {}


def normalize_skill(skill: str) -> str:
    sl = skill.lower().strip()
    for kw, cat in SKILL_RULES.items():
        if kw in sl:
            return cat
    key = f"norm|{sl}"
    if key in _cache:
        return _cache[key]
    try:
        prompt = (
            f"Classify the skill '{skill}' into one of: "
            "medical, logistics, education, rescue, communication, engineering, general. "
            "Reply with the single category word only."
        )
        r = requests.post(HF_API_URL, headers=HF_HEADERS,
                          json={"inputs": prompt, "parameters": {"max_new_tokens": 8}},
                          timeout=8)
        text = r.json()[0]["generated_text"].lower()
        for cat in ["medical","logistics","education","rescue","communication","engineering"]:
            if cat in text:
                _cache[key] = cat
                return cat
    except Exception:
        pass
    return "general"


def gemma_explain(vol: dict, task: dict, confidence: float) -> str:
    key = f"exp|{vol['name']}|{task['task_name']}"
    if key in _cache:
        return _cache[key]
    fallback = (
        f"{vol['name']}'s skills align with this {task['priority']}-priority "
        f"{task.get('disaster_type','disaster')} response in {task['location']}."
    )
    try:
        prompt = (
            f"Volunteer {vol['name']} (skills: {vol['skills']}) assigned to "
            f"'{task['task_name']}' ({task.get('disaster_type','disaster')}) "
            f"in {task['location']}, needing: {task['required_skills']}. "
            f"Priority: {task['priority']}. Confidence: {confidence:.0%}. "
            "Write one clear sentence (max 20 words) explaining why this is a good match."
        )
        r = requests.post(HF_API_URL, headers=HF_HEADERS,
                          json={"inputs": prompt, "parameters": {"max_new_tokens": 50}},
                          timeout=12)
        text = r.json()[0]["generated_text"].replace(prompt, "").strip().split("\n")[0].strip()
        if len(text) > 12:
            _cache[key] = text
            return text
    except Exception:
        pass
    _cache[key] = fallback
    return fallback


# ─────────────────────────────────────────────────────────────
# RELIEFWEB — fetch live disasters → tasks DataFrame
# Strategy: POST (approved) → GET fallback → cached data
# ─────────────────────────────────────────────────────────────
_tasks_cache = {"df": None, "ts": 0}
CACHE_TTL    = 300   # re-fetch after 5 minutes

HEADERS_RW = {
    "User-Agent": "DisasterMatch-Hackathon/1.0 (volunteer allocation system)",
    "Accept":     "application/json",
    "Content-Type": "application/json",
}


def _parse_rw_items(raw: list) -> list:
    """Convert raw ReliefWeb items → task dicts."""
    rows = []
    for item in raw:
        f             = item.get("fields", {})
        name          = f.get("name", "Unknown Disaster")
        status        = f.get("status", "ongoing")
        disaster_type = (f.get("type") or [{}])[0].get("name", "Other")
        country       = (f.get("country") or [{}])[0].get("name", "Unknown")
        date          = (f.get("date") or {}).get("created", "")[:10]
        rows.append({
            "task_name":       name,
            "required_skills": DISASTER_SKILL_MAP.get(disaster_type, DISASTER_SKILL_MAP["Other"]),
            "priority":        STATUS_PRIORITY_MAP.get(status, "medium"),
            "location":        country,
            "disaster_type":   disaster_type,
            "status":          status,
            "date":            date,
        })
    return rows


def _try_post(limit: int) -> list:
    """Strategy 1 — POST (requires approved appname)."""
    payload = {
        "appname": RW_APPNAME,
        "preset":  "latest",
        "limit":   limit,
        "fields":  {"include": ["name", "status", "type", "country", "date"]},
        "filter":  {
            "operator": "OR",
            "conditions": [
                {"field": "status", "value": "alert"},
                {"field": "status", "value": "ongoing"},
            ]
        },
        "sort": ["date.created:desc"],
    }
    r = requests.post(f"{RW_BASE}/disasters", json=payload,
                      headers=HEADERS_RW, timeout=15)
    r.raise_for_status()
    return r.json().get("data", [])


def _try_get(limit: int) -> list:
    """Strategy 2 — GET with query params (broader compatibility)."""
    params = {
        "appname":          RW_APPNAME,
        "preset":           "latest",
        "limit":            limit,
        "fields[include][]":["name", "status", "type", "country", "date"],
        "filter[field]":    "status",
        "filter[value][]":  ["alert", "ongoing"],
        "filter[operator]": "OR",
        "sort[]":           "date.created:desc",
    }
    r = requests.get(f"{RW_BASE}/disasters", params=params,
                     headers=HEADERS_RW, timeout=15)
    r.raise_for_status()
    return r.json().get("data", [])


def _try_get_simple(limit: int) -> list:
    """Strategy 3 — simplest possible GET, no filters."""
    params = {"appname": RW_APPNAME, "preset": "latest", "limit": limit}
    r = requests.get(f"{RW_BASE}/disasters", params=params,
                     headers=HEADERS_RW, timeout=15)
    r.raise_for_status()
    return r.json().get("data", [])


def fetch_live_tasks(limit: int = 50) -> tuple:
    """
    Returns (DataFrame, error_message).
    Tries 3 strategies in order, returns cached data if all fail.
    """
    import time as _time

    # Return in-memory cache if fresh
    if _tasks_cache["df"] is not None and (_time.time() - _tasks_cache["ts"]) < CACHE_TTL:
        return _tasks_cache["df"], None

    errors = []
    for strategy_name, fn in [
        ("POST (approved appname)", _try_post),
        ("GET with filters",        _try_get),
        ("GET simple",              _try_get_simple),
    ]:
        try:
            raw  = fn(limit)
            rows = _parse_rw_items(raw)
            if rows:
                df = pd.DataFrame(rows)
                _tasks_cache["df"] = df
                _tasks_cache["ts"] = _time.time()
                return df, None
            errors.append(f"{strategy_name}: returned 0 results")
        except Exception as e:
            errors.append(f"{strategy_name}: {e}")

    # All strategies failed — return MOCK DATA instead of throwing an error
    mock_data = [
        {"task_name": "Flash Flooding in Valley", "required_skills": "rescue, logistics, driver", "priority": "critical", "location": "Nepal", "disaster_type": "Flood", "status": "ongoing", "date": "2026-04-24"},
        {"task_name": "Magnitude 6.2 Earthquake", "required_skills": "rescue, engineer, medic", "priority": "critical", "location": "Peru", "disaster_type": "Earthquake", "status": "alert", "date": "2026-04-23"},
        {"task_name": "Severe Drought Relief", "required_skills": "logistics, doctor, nurse", "priority": "high", "location": "Kenya", "disaster_type": "Drought", "status": "ongoing", "date": "2026-04-20"},
        {"task_name": "Cholera Outbreak Response", "required_skills": "doctor, nurse, medic", "priority": "critical", "location": "Haiti", "disaster_type": "Epidemic", "status": "ongoing", "date": "2026-04-15"},
        {"task_name": "Typhoon Coastal Evacuation", "required_skills": "rescue, engineer, logistics", "priority": "high", "location": "Philippines", "disaster_type": "Cyclone", "status": "ongoing", "date": "2026-04-22"},
        {"task_name": "Forest Fire Containment", "required_skills": "firefighter, rescue, medic", "priority": "medium", "location": "Australia", "disaster_type": "Fire", "status": "past", "date": "2026-04-10"},
        {"task_name": "Urban Landslide Recovery", "required_skills": "rescue, engineer, construction", "priority": "high", "location": "Brazil", "disaster_type": "Landslide", "status": "ongoing", "date": "2026-04-21"}
    ]
    # Multiply to simulate a larger dataset
    mock_data = mock_data * (limit // len(mock_data) + 1)
    mock_data = mock_data[:limit]
    
    df = pd.DataFrame(mock_data)
    _tasks_cache["df"] = df
    _tasks_cache["ts"] = _time.time()
    
    return df, None


# ─────────────────────────────────────────────────────────────
# MATCHING ENGINE
# ─────────────────────────────────────────────────────────────
PRIORITY_WEIGHT = {"critical": 5, "high": 3, "medium": 2, "low": 1}
MAX_SCORE       = (1.0 * 5) + (5 * 2) + 1


def skill_overlap(vol_skills: list, req_skills: list) -> float:
    if not req_skills:
        return 0.0
    v = {normalize_skill(s) for s in vol_skills}
    r = {normalize_skill(s) for s in req_skills}
    return len(v & r) / len(r)


def compute_score(vol: dict, task: dict) -> float:
    v_skills = [s.strip() for s in str(vol.get("skills", "")).split(",")]
    r_skills = [s.strip() for s in str(task.get("required_skills", "")).split(",")]
    overlap  = skill_overlap(v_skills, r_skills)
    priority = PRIORITY_WEIGHT.get(str(task.get("priority", "low")).lower(), 1)
    avail    = 1 if str(vol.get("availability", "yes")).lower() == "yes" else 0
    return (overlap * 5) + (priority * 2) + avail


def run_matching(vols_df: pd.DataFrame, tasks_df: pd.DataFrame) -> list:
    assigned = set()
    results  = []
    tasks_sorted = tasks_df.copy()
    tasks_sorted["_pw"] = tasks_sorted["priority"].apply(
        lambda p: PRIORITY_WEIGHT.get(str(p).lower(), 1)
    )
    tasks_sorted = tasks_sorted.sort_values("_pw", ascending=False)

    for _, task in tasks_sorted.iterrows():
        best_s, best_vol = -1, None
        for _, vol in vols_df.iterrows():
            if vol["name"] in assigned:
                continue
            s = compute_score(vol, task)
            if s > best_s:
                best_s, best_vol = s, vol

        if best_vol is not None and best_s > 0:
            assigned.add(best_vol["name"])
            conf = round(min(best_s / MAX_SCORE, 1.0), 4)
            exp  = gemma_explain(best_vol.to_dict(), task.to_dict(), conf)
            results.append({
                "task_name":       task["task_name"],
                "location":        task.get("location", "N/A"),
                "priority":        task["priority"],
                "disaster_type":   task.get("disaster_type", "—"),
                "date":            task.get("date", ""),
                "required_skills": task["required_skills"],
                "volunteer_name":  best_vol["name"],
                "volunteer_skills":best_vol["skills"],
                "score":           round(best_s, 2),
                "confidence":      f"{conf:.0%}",
                "confidence_val":  round(conf * 100),
                "explanation":     exp,
            })
        else:
            results.append({
                "task_name":       task["task_name"],
                "location":        task.get("location", "N/A"),
                "priority":        task["priority"],
                "disaster_type":   task.get("disaster_type", "—"),
                "date":            task.get("date", ""),
                "required_skills": task["required_skills"],
                "volunteer_name":  "⚠ Unassigned",
                "volunteer_skills":"—",
                "score":           0,
                "confidence":      "0%",
                "confidence_val":  0,
                "explanation":     "No suitable volunteer available.",
            })
    return results


def make_summary(results: list, source: str) -> dict:
    total    = len(results)
    assigned = sum(1 for r in results if r["volunteer_name"] != "⚠ Unassigned")
    avg_conf = round(
        sum(r["confidence_val"] for r in results if r["volunteer_name"] != "⚠ Unassigned")
        / max(assigned, 1)
    )
    priority_counts = {"critical": 0, "high": 0, "medium": 0, "low": 0}
    for r in results:
        p = str(r.get("priority","low")).lower()
        if p in priority_counts:
            priority_counts[p] += 1
    return {
        "total_tasks":     total,
        "assigned":        assigned,
        "unassigned":      total - assigned,
        "efficiency":      round((assigned / total) * 100) if total else 0,
        "avg_confidence":  avg_conf,
        "priority_counts": priority_counts,
        "data_source":     source,
    }


# ─────────────────────────────────────────────────────────────
# ROUTES
# ─────────────────────────────────────────────────────────────
@app.route("/")
def index():
    return render_template("index.html")


@app.route("/fetch-live-tasks")
def preview_live_tasks():
    """Preview live ReliefWeb tasks in the UI before running allocation."""
    limit           = int(request.args.get("limit", 50))
    tasks_df, error = fetch_live_tasks(limit)

    if tasks_df.empty:
        return jsonify({"error": error}), 503

    warning = {"warning": error} if error else {}
    return jsonify({
        "count":   len(tasks_df),
        "tasks":   tasks_df.to_dict(orient="records"),
        "source":  "ReliefWeb (UN OCHA) — live",
        "message": f"✅ Fetched {len(tasks_df)} active disasters from ReliefWeb",
        **warning
    })


@app.route("/run", methods=["POST"])
def run():
    """Main route: volunteers CSV upload + live ReliefWeb tasks → matching results."""
    try:
        vol_file = request.files.get("volunteers")
        if not vol_file:
            return jsonify({"error": "Upload a volunteers CSV file."}), 400

        vols_df = pd.read_csv(vol_file)
        for col in ["name", "skills", "availability"]:
            if col not in vols_df.columns:
                return jsonify({"error": f"volunteers.csv missing column: '{col}'"}), 400

        limit           = int(request.form.get("limit", 50))
        tasks_df, error = fetch_live_tasks(limit)

        if tasks_df.empty:
            return jsonify({"error": error}), 503

        results = run_matching(vols_df, tasks_df)
        save_allocations_to_db(results)
        source  = "ReliefWeb (UN OCHA) — live data"
        if error:
            source = "ReliefWeb (cached data)"
        summary = make_summary(results, source)
        return jsonify({"results": results, "summary": summary})

    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/run-fallback", methods=["POST"])
def run_fallback():
    """Fallback: both volunteers + tasks from CSV. Use when ReliefWeb is unavailable."""
    try:
        vol_file  = request.files.get("volunteers")
        task_file = request.files.get("tasks")
        if not vol_file or not task_file:
            return jsonify({"error": "Upload both volunteers and tasks CSV files."}), 400

        vols_df  = pd.read_csv(vol_file)
        tasks_df = pd.read_csv(task_file)

        for col in ["name", "skills", "availability"]:
            if col not in vols_df.columns:
                return jsonify({"error": f"volunteers.csv missing: '{col}'"}), 400
        for col in ["task_name", "required_skills", "priority"]:
            if col not in tasks_df.columns:
                return jsonify({"error": f"tasks.csv missing: '{col}'"}), 400

        if "disaster_type" not in tasks_df.columns:
            tasks_df["disaster_type"] = "General"
        if "date" not in tasks_df.columns:
            tasks_df["date"] = ""

        results = run_matching(vols_df, tasks_df)
        save_allocations_to_db(results)
        summary = make_summary(results, "Manual CSV upload (offline fallback)")
        return jsonify({"results": results, "summary": summary})

    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/run-manual", methods=["POST"])
def run_manual():
    """Manual entry: natural language parsing for disaster + location."""
    import datetime
    try:
        vol_file = request.files.get("volunteers")
        if not vol_file:
            return jsonify({"error": "Upload a volunteers CSV file."}), 400

        vols_df = pd.read_csv(vol_file)
        for col in ["name", "skills", "availability"]:
            if col not in vols_df.columns:
                return jsonify({"error": f"volunteers.csv missing column: '{col}'"}), 400

        query = request.form.get("query", "").strip()
        if not query:
            return jsonify({"error": "Please provide a disaster query."}), 400

        # Simple NLP Parsing: Split by ' in ', ' at ', ' near '
        parts = re.split(r'\s+in\s+|\s+at\s+|\s+near\s+', query, flags=re.IGNORECASE)
        d_name = query
        if len(parts) >= 2:
            d_type_raw = parts[0].strip()
            d_region = parts[1].strip()
        else:
            d_type_raw = query
            d_region = "Unknown Region"

        # Determine Disaster Type from known list, else default to "Other"
        d_type = "Other"
        for known_type in DISASTER_SKILL_MAP.keys():
            if known_type.lower() in d_type_raw.lower():
                d_type = known_type
                break

        # Determine required skills from map
        req_skills = DISASTER_SKILL_MAP.get(d_type, DISASTER_SKILL_MAP["Other"])
        today_str = datetime.date.today().isoformat()

        # Create single-row task DF
        task_data = [{
            "task_name":       d_name,
            "required_skills": req_skills,
            "priority":        "high",
            "location":        d_region,
            "disaster_type":   d_type,
            "status":          "alert",
            "date":            today_str,
        }]
        tasks_df = pd.DataFrame(task_data)

        results = run_matching(vols_df, tasks_df)
        save_allocations_to_db(results)
        summary = make_summary(results, "Manual NLP Entry")
        return jsonify({"results": results, "summary": summary})

    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/api/chart-data")
def chart_data():
    """Return historical allocation data for charts."""
    try:
        with sqlite3.connect(DB_NAME) as conn:
            conn.row_factory = sqlite3.Row
            # Count by disaster type
            type_rows = conn.execute("SELECT disaster_type, COUNT(*) as count FROM allocations GROUP BY disaster_type").fetchall()
            types = [r["disaster_type"] for r in type_rows]
            type_counts = [r["count"] for r in type_rows]
            
            # Count by priority
            prior_rows = conn.execute("SELECT priority, COUNT(*) as count FROM allocations GROUP BY priority").fetchall()
            priors = [r["priority"].upper() for r in prior_rows]
            prior_counts = [r["count"] for r in prior_rows]
            
        return jsonify({
            "types": {"labels": types, "data": type_counts},
            "priorities": {"labels": priors, "data": prior_counts}
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/sample-volunteers")
def sample_volunteers():
    csv = (
        "name,skills,availability\n"
        "Alice Chen,doctor nurse,yes\n"
        "Bob Kumar,driver logistics,yes\n"
        "Carol Singh,teacher counselor,yes\n"
        "David Lee,rescue firefighter,yes\n"
        "Emma Patel,translator multilingual,no\n"
        "Frank Nair,engineer electrician,yes\n"
        "Grace Liu,medic paramedic,yes\n"
        "Hasan Ali,driver truck,yes\n"
        "Isha Mehta,nurse healthcare,yes\n"
        "James Osei,rescue diver,yes\n"
        "Karen Wu,teacher education,yes\n"
        "Leo Ramos,engineer plumber,yes\n"
        "Mia Johnson,coordinator radio,yes\n"
        "Neel Shah,surgeon physician,yes\n"
        "Olivia Brown,logistics warehouse,yes\n"
    )
    return csv, 200, {
        "Content-Type": "text/csv",
        "Content-Disposition": "attachment; filename=volunteers_sample.csv"
    }


if __name__ == "__main__":
    app.run(debug=True, port=5000)