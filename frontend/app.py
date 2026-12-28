import glob, json, sys, urllib.request
from pathlib import Path
import joblib, pandas as pd
from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, JSONResponse

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import train_lapd_models as m

app = FastAPI()
API_URL = "http://localhost:8000/predict"
TEST_CSV = ROOT / "data/processed/test.csv"
NUM, CAT = m.NUMERIC, m.CATEGORICAL

METRICS = {
    "lgbm":     {"best": True,  "name": "⭐ LightGBM (Meilleur modèle — Élu CV)", "acc": "79.18 %", "rec": "71.27 %", "f1": "0.5374", "auc": "0.8541", "cost": "5 137", "thr": 0.575},
    "rf":       {"best": False, "name": "RandomForest (optimisé)",               "acc": "79.56 %", "rec": "72.99 %", "f1": "0.5478", "auc": "0.8561", "cost": "4 976", "thr": 0.539},
    "hgb":      {"best": False, "name": "HistGradientBoosting",                  "acc": "80.48 %", "rec": "67.77 %", "f1": "0.5409", "auc": "0.8511", "cost": "5 118", "thr": 0.621},
    "xgb":      {"best": False, "name": "XGBoost",                               "acc": "79.41 %", "rec": "69.62 %", "f1": "0.5342", "auc": "0.8542", "cost": "5 193", "thr": 0.611},
    "logreg":   {"best": False, "name": "LogisticRegression (refaite)",          "acc": "79.35 %", "rec": "68.54 %", "f1": "0.5297", "auc": "0.8380", "cost": "5 264", "thr": 0.621},
    "champion": {"best": False, "name": "Champion Production (ONNX LogReg v3)",  "acc": "78.60 %", "rec": "67.00 %", "f1": "—",      "auc": "—",      "cost": "5 446", "thr": 0.6134},
}

MODELS = {}
SPECS = [
    ("lgbm", "lgbm_n15_*.joblib"),
    ("rf", "rf_n6_*.joblib"),
    ("hgb", "hgb_n15_*.joblib"),
    ("xgb", "xgb_n15_*.joblib"),
    ("logreg", "logreg_*.joblib"),
]
for key, pat in SPECS:
    files = sorted(glob.glob(str(ROOT / "resultats/checkpoints" / pat)))
    if files:
        MODELS[key] = {**METRICS[key], "key": key, "pipe": joblib.load(files[-1])["pipeline"]}
MODELS["champion"] = {**METRICS["champion"], "key": "champion"}

HTML = """<!doctype html><html lang="fr"><head><meta charset="utf-8"><title>Scoring LAPD Multi-Modèles</title>
<style>body{font-family:system-ui;max-width:960px;margin:20px auto;padding:0 16px;background:#f4f6f9;color:#1e293b}
.card{background:#fff;padding:22px;border-radius:12px;box-shadow:0 2px 10px rgba(0,0,0,.08);margin-bottom:18px}
table{width:100%;border-collapse:collapse;font-size:13px;margin-top:8px}
th,td{padding:8px 10px;border-bottom:1px solid #e2e8f0;text-align:center}
th{background:#1e293b;color:#fff} td:first-child,th:first-child{text-align:left}
tr.best{background:#fef3c7;font-weight:700}
.top{margin-bottom:16px;padding:12px;background:#eef2ff;border-radius:8px}
.grid{display:grid;grid-template-columns:repeat(3,1fr);gap:12px}
label{display:block;font-size:12px;font-weight:600;color:#334155;margin-bottom:4px}
input,select{width:100%;padding:8px;border:1px solid #cbd5e1;border-radius:6px;box-sizing:border-box;font-size:13px}
.btns{margin-top:16px;display:flex;gap:10px}
button{padding:10px 18px;border:none;border-radius:8px;font-weight:600;cursor:pointer}
.primary{background:#2563eb;color:#fff}.secondary{background:#e2e8f0;color:#1e293b}
.res{margin-top:18px;padding:16px;border-radius:8px;display:none}
.ok{background:#dcfce7;border:1px solid #86efac;color:#14532d}
.no{background:#fef3c7;border:1px solid #fcd34d;color:#78350f}</style></head><body>
<div class="card"><h3>Comparatif des performances sur le jeu de test (16 807 dossiers)</h3>
<table><thead><tr><th>Modèle</th><th>Accuracy</th><th>Recall (TPR)</th><th>F1-score</th><th>ROC AUC</th><th>Coût test</th><th>Seuil</th></tr></thead>
<tbody id="tbl"></tbody></table></div>
<div class="card"><h2>Prédiction d'élucidation LAPD — Tester un dossier</h2>
<form id="f"><div class="top"><label for="model">Choisir le modèle de Machine Learning :</label>
<select id="model" name="model"></select></div>
<div class="grid" id="fields"></div>
<div class="btns"><button type="submit" class="primary">Prédire avec ce modèle</button>
<button type="button" class="secondary" onclick="loadSample()">Charger un dossier réel (test.csv)</button></div></form>
<div id="out" class="res"></div></div>
<script>
const NUM=["TIME OCC","Vict Age","LAT","LON","report_delay_days","weapon_present"];
const CAT=["AREA","Rpt Dist No","Part 1-2","Crm Cd","Vict Sex","Vict Descent","Premis Cd"];
const DEF={"TIME OCC":1430,"Vict Age":34,"LAT":34.05,"LON":-118.24,"report_delay_days":1,"weapon_present":1,"AREA":1,"Rpt Dist No":152,"Part 1-2":1,"Crm Cd":624,"Vict Sex":"M","Vict Descent":"H","Premis Cd":101};
fetch("/models").then(r=>r.json()).then(ms=>{
  const s=document.getElementById("model"), t=document.getElementById("tbl");
  ms.forEach(m=>{
    s.innerHTML+=`<option value="${m.key}">${m.name} — Acc: ${m.acc} | Recall: ${m.rec} | F1: ${m.f1}</option>`;
    t.innerHTML+=`<tr class="${m.best?"best":""}"><td>${m.name}</td><td>${m.acc}</td><td>${m.rec}</td><td>${m.f1}</td><td>${m.auc}</td><td>${m.cost}</td><td>${m.thr}</td></tr>`;
  });
});
const g=document.getElementById("fields");
[...NUM,...CAT].forEach(k=>{g.innerHTML+=`<div><label>${k}</label><input name="${k}" id="in_${k}" value="${DEF[k]}" required></div>`;});
async function loadSample(){const r=await fetch("/sample");const d=await r.json();for(const[k,v]of Object.entries(d)){const el=document.getElementById("in_"+k);if(el)el.value=v??"";}}
document.getElementById("f").onsubmit=async(e)=>{e.preventDefault();const inst={};
NUM.forEach(k=>{const v=document.getElementById("in_"+k).value;inst[k]=v===""?null:parseFloat(v);});
CAT.forEach(k=>{const v=document.getElementById("in_"+k).value;inst[k]=v===""?null:(/^-?\\d+$/.test(v)?parseInt(v):v);});
const model=document.getElementById("model").value;
const r=await fetch("/api/predict",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({model,instances:[inst]})});
const res=await r.json();const o=document.getElementById("out");o.style.display="block";
if(!r.ok){o.className="res no";o.innerHTML="<b>Erreur :</b> "+JSON.stringify(res);return;}
const p=res.predictions[0];const ok=p.prediction===1;o.className="res "+(ok?"ok":"no");
o.innerHTML=`<h3>${ok?"✅ Affaire élucidée (1)":"⏳ Affaire non élucidée (0)"}</h3>
<p><b>Modèle :</b> ${res.name} | <b>Probabilité :</b> ${(p.probability*100).toFixed(2)} % | <b>Seuil :</b> ${res.thr}</p>
<p><b>Métriques du modèle :</b> Accuracy = ${res.acc} | Recall = ${res.rec} | F1-score = ${res.f1}</p>`;};
</script></body></html>"""

@app.get("/", response_class=HTMLResponse)
def index(): return HTML

@app.get("/models")
def list_models(): return [{k: v for k, v in m.items() if k != "pipe"} for m in MODELS.values()]

@app.get("/sample")
def sample():
    df = pd.read_csv(TEST_CSV)
    row = df[NUM + CAT].dropna().sample(1).iloc[0].to_dict()
    return {k: (None if pd.isna(v) else (int(v) if isinstance(v, float) and v.is_integer() and k in CAT else v)) for k, v in row.items()}

@app.post("/api/predict")
async def predict(req: Request):
    data = await req.json()
    key = data.get("model", "lgbm")
    entry = MODELS[key]
    instances = data["instances"]
    if key == "champion":
        payload = json.dumps({"instances": instances}).encode()
        r = urllib.request.Request(API_URL, data=payload, headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(r, timeout=10) as resp:
                out = json.loads(resp.read())
                return JSONResponse({**{k: v for k, v in entry.items() if k != "pipe"}, "predictions": out["predictions"]})
        except Exception as e:
            return JSONResponse({"error": str(e)}, status_code=502)
    df = pd.DataFrame(instances)
    prob = float(entry["pipe"].predict_proba(df)[0, 1])
    pred = int(prob >= entry["thr"])
    return JSONResponse({**{k: v for k, v in entry.items() if k != "pipe"}, "predictions": [{"probability": prob, "prediction": pred}]})
