# DisasterMatch — Smart Relief Allocation System
### Hackathon Project | Flask + Gemma (HuggingFace) + Hybrid Matching Engine

---

## 🗂️ Project Structure

```
disaster_relief/
├── app.py                    ← Flask backend + matching engine
├── requirements.txt
├── templates/
│   └── index.html            ← Full UI (upload + dashboard)
├── data/
│   ├── volunteers_sample.csv
│   └── tasks_sample.csv
└── README.md
```

---

## ⚙️ Setup (5 minutes)

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Get your HuggingFace API token
- Go to https://huggingface.co/settings/tokens
- Create a free account → Settings → Access Tokens → New Token (READ)
- Copy the token

### 3. Paste token in app.py
Open `app.py` and replace line 16:
```python
HF_TOKEN = "YOUR_HUGGINGFACE_TOKEN_HERE"
```
with:
```python
HF_TOKEN = "hf_xxxxxxxxxxxxxxxxxxxx"   # your actual token
```

### 4. Run the app
```bash
python app.py
```

### 5. Open browser
```
http://localhost:5000
```

---

## 📊 CSV Format

### volunteers.csv
| Column       | Description                         | Example          |
|--------------|-------------------------------------|------------------|
| name         | Volunteer full name                 | Alice Chen       |
| skills       | Comma-separated skills              | doctor, nurse    |
| availability | yes / no                            | yes              |

### tasks.csv
| Column          | Description                    | Example          |
|-----------------|--------------------------------|------------------|
| task_name       | Name of the task               | Emergency Surgery|
| required_skills | Comma-separated skills needed  | doctor, surgeon  |
| priority        | critical / high / medium / low | critical         |
| location        | Where the task is              | City Hospital    |

---

## 🧠 How the Matching Works

```
Score = (Skill Overlap × 5) + (Priority Weight × 2) + Availability
```

| Priority | Weight |
|----------|--------|
| critical | 5      |
| high     | 3      |
| medium   | 2      |
| low      | 1      |

- Tasks are sorted by priority (critical first)
- Each volunteer is assigned to at most ONE task (greedy)
- Confidence = Score / Max Possible Score

---

## 🤖 AI Layer (Gemma via HuggingFace)

Two uses of AI:
1. **Skill Normalization** — unknown skills are classified by Gemma
2. **Match Explanation** — one-sentence human-readable reason for each match

Fallback: if API is down/slow, a rule-based explanation is shown instead. Demo never breaks.

---

## 🏆 Demo Script (For Judges)

> "We built a hybrid resource allocation system for disaster relief coordination."

> "The core is a rule-based greedy matching engine that assigns volunteers to tasks by priority, skill overlap, and availability."

> "On top of that, we layered Gemma AI for two things: normalizing unusual skill descriptions, and generating human-readable explanations for every match — improving trust and transparency."

> "The system degrades gracefully — if the AI API is unavailable, the core allocation still works perfectly."

---

## 🚀 Tech Stack

- **Backend**: Python + Flask
- **AI**: Google Gemma 2B via HuggingFace Inference API
- **Frontend**: Vanilla HTML/CSS/JS (zero dependencies)
- **Data**: Pandas CSV processing

---

## ⚠️ Hackathon Tips

- Use the sample CSVs to demo if live upload fails
- Pre-run once to cache AI explanations before presenting
- If HF API is slow, the fallback explanations look professional too
- Keep the browser tab open during demo (don't refresh mid-demo)