import json, random, urllib.request
from pathlib import Path
import pandas as pd
from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, JSONResponse

app = FastAPI()
API_URL = "http://localhost:8000/predict"
TEST_CSV = Path(__file__).resolve().parents[1] / "data/processed/test.csv"
NUM = ["TIME OCC","Vict Age","LAT","LON","report_delay_days","weapon_present"]
CAT = ["AREA","Rpt Dist No","Part 1-2","Crm Cd","Vict Sex","Vict Descent","Premis Cd"]

HTML = """<!doctype html><html lang="fr"><head><meta charset="utf-8"><title>Scoring LAPD</title>
<style>body{font-family:system-ui;max-width:860px;margin:24px auto;padding:0 16px;background:#f4f6f9}
.card{background:#fff;padding:24px;border-radius:12px;box-shadow:0 2px 10px rgba(0,0,0,.08)}
.grid{display:grid;grid-template-columns:repeat(3,1fr);gap:12px}
label{display:block;font-size:12px;font-weight:600;color:#334155;margin-bottom:4px}
input,select{width:100%;padding:8px;border:1px solid #cbd5e1;border-radius:6px;box-sizing:border-box}
.btns{margin-top:18px;display:flex;gap:10px}
button{padding:10px 18px;border:none;border-radius:8px;font-weight:600;cursor:pointer}
.primary{background:#2563eb;color:#fff}.secondary{background:#e2e8f0;color:#1e293b}
.res{margin-top:20px;padding:16px;border-radius:8px;display:none}
.ok{background:#dcfce7;border:1px solid #86efac;color:#14532d}
.no{background:#fef3c7;border:1px solid #fcd34d;color:#78350f}</style></head><body>
<div class="card"><h2>Prédiction d'élucidation LAPD (lapd-crime-clearance)</h2>
<form id="f"><div class="grid" id="fields"></div>
<div class="btns"><button type="submit" class="primary">Prédire</button>
<button type="button" class="secondary" onclick="loadSample()">Charger un dossier réel (test.csv)</button></div></form>
<div id="out" class="res"></div></div>
<script>
const NUM=["TIME OCC","Vict Age","LAT","LON","report_delay_days","weapon_present"];
const CAT=["AREA","Rpt Dist No","Part 1-2","Crm Cd","Vict Sex","Vict Descent","Premis Cd"];
const DEF={"TIME OCC":1430,"Vict Age":34,"LAT":34.05,"LON":-118.24,"report_delay_days":1,"weapon_present":1,"AREA":1,"Rpt Dist No":152,"Part 1-2":1,"Crm Cd":624,"Vict Sex":"M","Vict Descent":"H","Premis Cd":101};
const g=document.getElementById("fields");
[...NUM,...CAT].forEach(k=>{g.innerHTML+=`<div><label>${k}</label><input name="${k}" id="in_${k}" value="${DEF[k]}" required></div>`;});
async function loadSample(){const r=await fetch("/sample");const d=await r.json();for(const[k,v]of Object.entries(d)){const el=document.getElementById("in_"+k);if(el)el.value=v??"";}}
document.getElementById("f").onsubmit=async(e)=>{e.preventDefault();const inst={};
NUM.forEach(k=>{const v=document.getElementById("in_"+k).value;inst[k]=v===""?null:parseFloat(v);});
CAT.forEach(k=>{const v=document.getElementById("in_"+k).value;inst[k]=v===""?null:(/^-?\\d+$/.test(v)?parseInt(v):v);});
const r=await fetch("/api/predict",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({instances:[inst]})});
const res=await r.json();const o=document.getElementById("out");o.style.display="block";
if(!r.ok){o.className="res no";o.innerHTML="<b>Erreur :</b> "+JSON.stringify(res);return;}
const p=res.predictions[0];const ok=p.prediction===1;o.className="res "+(ok?"ok":"no");
o.innerHTML=`<h3>${ok?"✅ Affaire élucidée (1)":"⏳ Affaire non élucidée (0)"}</h3>
<p><b>Probabilité :</b> ${(p.probability*100).toFixed(2)} % | <b>Seuil :</b> ${res.threshold.toFixed(4)} | <b>Modèle :</b> v${res.model_version}</p>`;};
</script></body></html>"""

@app.get("/", response_class=HTMLResponse)
def index(): return HTML

@app.get("/sample")
def sample():
    df = pd.read_csv(TEST_CSV)
    row = df[NUM + CAT].dropna().sample(1).iloc[0].to_dict()
    return {k: (None if pd.isna(v) else (int(v) if isinstance(v, float) and v.is_integer() and k in CAT else v)) for k, v in row.items()}

@app.post("/api/predict")
async def predict(req: Request):
    body = await req.body()
    r = urllib.request.Request(API_URL, data=body, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(r, timeout=10) as resp:
            return JSONResponse(json.loads(resp.read()))
    except Exception as e:
        return JSONResponse({"error": str(e)}, status_code=502)
