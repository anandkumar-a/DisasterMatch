# DisasterMatch — Smart Relief Allocation System
### Hackathon Project | Flask + Gemma (HuggingFace) + ReliefWeb + Hybrid Matching Engine

---

## 🗂️ Project Structure

```
disaster_relief/
├── app.py                    ← Flask backend, API, matching engine & DB logic
├── requirements.txt
├── disaster_db.sqlite        ← SQLite database for historical logging
├── templates/
│   └── index.html            ← Full UI (upload, dynamic UI, charts, and dashboard)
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

## 🌟 Key Features

1. **Live Data Integration**: Directly pulls active worldwide disasters from the **UN ReliefWeb API** in real-time.
2. **Hybrid AI Engine**: 
   - A fast rule-based greedy algorithm scores and assigns volunteers to tasks based on skill overlap and priority.
   - **Google Gemma 2B (LLM)** normalizes messy skill inputs and generates human-readable explanations for why matches were made (Explainable AI).
3. **NLP Manual Entry**: A robust natural-language parser allows users to type queries like "Flood in Chennai" and automatically triggers the allocation process.
4. **Persistent Logging**: A built-in **SQLite** database stores all historical allocations.
5. **Live Analytics**: A gorgeous, real-time dashboard powered by **Chart.js** displaying visual charts of allocations by priority and disaster type.
6. **Resilience**: Features offline CSV fallback modes if the ReliefWeb API or HuggingFace endpoints go down, guaranteeing the demo never breaks.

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

## 🏆 Demo Script (For Judges)

> "We built a hybrid resource allocation system for disaster relief coordination."

> "Instead of static data, our platform pulls active, real-time disasters globally using the UN OCHA ReliefWeb API."

> "Our core is a rule-based matching engine that assigns human volunteers to these live disasters based on priority, skill overlap, and availability. All successful assignments are permanently logged into an SQLite database, which powers the live Chart.js analytics you see on our dashboard."

> "To make the system truly intelligent, we layered Google's Gemma LLM on top. It acts as an Explainable AI, generating a human-readable sentence for every match to build trust with coordinators. It also normalizes messy volunteer skill inputs (like understanding that 'mountain climbing' equals 'rescue')."

> "Finally, the system is bulletproof for the real world — if the APIs go down, it seamlessly falls back to offline CSV uploads and rule-based explanations, ensuring operations never stop."

---

## 🚀 Tech Stack

- **Backend**: Python, Flask, SQLite3
- **AI**: Google Gemma 2B via HuggingFace Inference API
- **External API**: UN OCHA ReliefWeb
- **Frontend**: Vanilla HTML/CSS/JS with Particle canvas backgrounds and dynamic gradients
- **Data & Viz**: Pandas, Chart.js

---

## ⚠️ Hackathon Tips

- Use the sample CSVs to demo if live upload fails
- Pre-run once to cache AI explanations before presenting
- If HF API is slow, the fallback explanations look professional too
- Keep the browser tab open during demo (don't refresh mid-demo)
