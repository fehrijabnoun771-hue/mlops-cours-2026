"""Frontend LAPD crime clearance. Lancer depuis la racine : python frontend/app.py"""
import json
from pathlib import Path
from typing import Literal

import joblib
import pandas as pd
import requests
import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field, ValidationError, create_model, model_validator

HERE = Path(__file__).resolve().parent
import sys
ROOT = HERE.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
API_ONNX = "http://localhost:8000/predict"

def F(n, s, label, aide, d, lo=None, hi=None, opts=None, dec=False):
    return dict(n=n, s=s, label=label, aide=aide, d=d, lo=lo, hi=hi, opts=opts, dec=dec)

# Source unique des règles : utilisée par le serveur ET par le navigateur
FIELDS = [
    F("TIME OCC", 0, "Time of Occurrence", "hhmm format: 830 = 08:30", 1500, 0, 2359),
    F("LAT", 0, "Latitude", "Los Angeles: 33.60 to 34.40", 34.05, 33.6, 34.4, dec=True),
    F("LON", 0, "Longitude", "Los Angeles: -118.70 to -118.10", -118.24, -118.7, -118.1, dec=True),
    F("AREA", 0, "LAPD Area", "1 = Central, 4 = Hollenbeck (1 to 21)", 1, 1, 21),
    F("Rpt Dist No", 0, "Reporting District", "Sub-sector, e.g. 152 or 421", 152, 100, 2199),
    F("Part 1-2", 1, "Crime Severity", "FBI/LAPD classification", 1, opts={1: "Major crime (Part 1)", 2: "Minor offense (Part 2)"}),
    F("Crm Cd", 1, "Crime Code", "624 battery, 510 stolen vehicle, 330 burglary from vehicle, 230 assault w/ deadly weapon", 624, 100, 999),
    F("Premis Cd", 1, "Premises Code", "101 street, 501 single-family home, 502 apartment, 108 parking lot, 203 store", 101, 100, 999),
    F("weapon_present", 1, "Weapon Present", "Weapon or armed threat recorded", 1, opts={0: "No (no weapon)", 1: "Yes (weapon reported)"}),
    F("report_delay_days", 1, "Report Delay (days)", "0 = same day (0 to 1500)", 1, 0, 1500),
    F("Vict Age", 2, "Victim Age", "0 = unknown age, otherwise 1 to 110 years", 34, 0, 110),
    F("Vict Sex", 2, "Victim Sex", "As recorded in LAPD report", "M", opts={"M": "Male", "F": "Female", "X": "Unknown / unspecified"}),
    F("Vict Descent", 2, "Victim Descent", "LAPD demographic code", "H", opts={"H": "Hispanic / Latino", "W": "White", "B": "Black", "O": "Other", "A": "Asian", "X": "Unknown"}),
]

# clé: (nom, motif du fichier joblib, seuil, accuracy, recall, f1, auc, coût)
MODELS = {
    "lightgbm": ("⭐ LightGBM", "lightgbm|lgbm", .575, 79.18, 71.27, .5374, .8541, 5137),
    "rf": ("RandomForest (tuned)", "forest|rf", .539, 79.56, 72.99, .5478, .8561, 4976),
    "hgb": ("HistGradientBoosting", "hist|hgb", .621, 80.48, 67.77, .5409, .8511, 5118),
    "xgb": ("XGBoost", "xgb", .611, 79.41, 69.62, .5342, .8542, 5193),
    "logreg": ("LogisticRegression (retrained)", "logistic|logreg", .621, 79.35, 68.54, .5297, .8380, 5264),
    "champion": ("Champion Production (ONNX LogReg v3)", None, .6134, 78.60, 67.0, None, None, 5446),
}

def champ(f):
    if f["opts"]:
        return (Literal[tuple(f["opts"])], Field(alias=f["n"]))
    return (float if f["dec"] else int, Field(alias=f["n"], ge=f["lo"], le=f["hi"], allow_inf_nan=False))

class Base(BaseModel):
    model_config = ConfigDict(extra="forbid")

    @model_validator(mode="after")
    def regles(self):
        if self.TIME_OCC % 100 > 59:
            raise ValueError("TIME OCC: minutes must be between 00 and 59")
        return self

Dossier = create_model("Dossier", __base__=Base,
    **{f["n"].replace(" ", "_").replace("-", "_"): champ(f) for f in FIELDS})

class Demande(BaseModel):
    modele: Literal[tuple(MODELS)]
    dossier: Dossier

CACHE = {}

def charger(cle):
    if cle not in CACHE:
        motif = MODELS[cle][1]
        files = [p for p in sorted((ROOT / "resultats/checkpoints").glob("*.joblib"))
                 if any(x in p.stem.lower().replace("_", "") for x in motif.split("|"))]
        if not files:
            raise RuntimeError(f"Aucun fichier .joblib contenant « {motif} »")
        obj = joblib.load(files[0])
        if isinstance(obj, dict):
            obj = obj.get("pipeline", obj.get("model"))
        CACHE[cle] = obj
    return CACHE[cle]

def trouver_proba(r):
    """Cherche la probabilité dans la réponse de l'API ONNX."""
    if isinstance(r, dict):
        for k in ("probability", "probabilities", "proba", "score", "scores", "predictions"):
            if k in r:
                return trouver_proba(r[k])
    if isinstance(r, list) and r:
        return trouver_proba(r[-1] if len(r) == 2 else r[0])
    if isinstance(r, float) and 0 <= r <= 1:
        return r
    raise RuntimeError("Format de réponse ONNX non reconnu")

def predire(cle, d):
    nom, _, seuil, *_ = MODELS[cle]
    if cle == "champion":
        import numpy as np, onnxruntime as ort
        if "champion" not in CACHE:
            CACHE["champion"] = ort.InferenceSession(str(ROOT / "packaging/model/model.onnx"), providers=["CPUExecutionProvider"])
        sess = CACHE["champion"]
        dc = {k.replace(' ', '_').replace('-', '_'): v for k, v in d.items()}
        feed = {i.name: np.array([[None if dc[i.name] is None else (float(dc[i.name]) if "float" in i.type else str(dc[i.name]))]], dtype=object if "string" in i.type else (np.float64 if "double" in i.type else (np.int64 if "int" in i.type else np.float32))) for i in sess.get_inputs()}
        out = sess.run(None, feed)
        probs = out[1][0] if len(out) > 1 else out[0][0]
        p = float(probs[1] if isinstance(probs, dict) else probs[-1])
    else:
        m = charger(cle)
        X = pd.DataFrame([d])
        if hasattr(m, "feature_names_in_"):
            X = X[list(m.feature_names_in_)]
        p = float(m.predict_proba(X)[0, 1])
    return dict(cle=cle, nom=nom, proba=p, seuil=seuil, classe=int(p >= seuil))

app = FastAPI(title="LAPD crime clearance")
if (HERE / "static").is_dir():
    app.mount("/static", StaticFiles(directory=HERE / "static"), name="static")

@app.post("/api/predict")
def api_predict(q: Demande):
    try:
        return predire(q.modele, q.dossier.model_dump(by_alias=True))
    except Exception as e:
        raise HTTPException(503, f"Model unavailable: {e}")

@app.post("/api/compare")
def api_compare(d: Dossier):
    out = []
    for cle in MODELS:
        try:
            out.append(predire(cle, d.model_dump(by_alias=True)))
        except Exception as e:
            out.append(dict(cle=cle, nom=MODELS[cle][0], erreur=str(e)))
    return out

@app.get("/api/sample")
def api_sample():
    path = ROOT / "data/processed/test.csv"
    if not path.exists():
        raise HTTPException(404, "data/processed/test.csv introuvable")
    for _, r in pd.read_csv(path).sample(frac=1).head(50).iterrows():
        try:
            d = {f["n"]: getattr(r[f["n"]], "item", lambda: r[f["n"]])() for f in FIELDS}
            d = {k: int(v) if k not in ("LAT", "LON") and isinstance(v, float) and v.is_integer() else v for k, v in d.items()}
            d["Vict Age"] = 0 if pd.isna(d["Vict Age"]) else max(0, d["Vict Age"])
            d["Vict Sex"] = d["Vict Sex"] if d["Vict Sex"] in ("M", "F") else "X"
            c = d["Vict Descent"]
            if c not in ("H", "W", "B", "O", "A", "X"):
                d["Vict Descent"] = "X" if pd.isna(c) else "A" if c in "CDFJKLVZ" else "O"
            d = Dossier.model_validate(d).model_dump(by_alias=True)
            return dict(dossier=d, reel=int(r["cleared"]) if "cleared" in r else None)
        except (ValidationError, KeyError, ValueError, TypeError):
            continue
    raise HTTPException(404, "Aucune ligne valide trouvée dans test.csv")

PAGE = r"""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>LAPD Crime Clearance Prediction</title>
<link href="https://fonts.googleapis.com/css2?family=Public+Sans:wght@400;600;700&display=swap" rel="stylesheet">
<style>
:root{--navy:#0b1730;--ink:#17233d;--mut:#5d6a82;--line:#dce2ec;--bg:#f4f6f9;--blue:#1d4ed8;--red:#c22740;--green:#0f7b55;--amber:#8f5b0a}
*{box-sizing:border-box}html{scroll-behavior:smooth;scroll-padding-top:72px}body{margin:0;background:var(--bg);color:var(--ink);font:15px/1.45 'Public Sans',system-ui,sans-serif}
h1,h2,p{margin:0 0 10px}h1{font-size:clamp(24px,3vw,36px);line-height:1.15;letter-spacing:-.02em}h2{font-size:17px}small{display:block;color:var(--mut);font-weight:400}
nav{position:sticky;top:0;z-index:5;height:60px;display:flex;align-items:center;gap:24px;padding:0 max(16px,calc(50% - 600px));background:var(--navy);color:#fff;border-bottom:3px solid var(--red)}
nav img{width:38px;height:38px;border-radius:50%;background:#fff;object-fit:contain;padding:2px}nav b{margin:0 auto 0 -12px}nav a{color:#c9d4ea;text-decoration:none}nav a:hover{color:#fff}
header{background:linear-gradient(90deg,var(--navy) 40%,#0b173066),url(/static/police.jpg) center 55%/cover;color:#fff;padding:36px max(16px,calc(50% - 600px)) 72px}header p{max-width:62ch;color:#d5def0}
main{max-width:1232px;margin:-42px auto 0;padding:0 16px 32px}.card{background:#fff;border:1px solid var(--line);border-radius:10px;padding:18px;margin-bottom:16px}
#kpi{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));padding:0}#kpi div{padding:14px 18px;border-right:1px solid var(--line)}#kpi b{font-size:22px}
.grid{display:grid;grid-template-columns:minmax(0,1fr) 370px;gap:16px;align-items:start}aside{position:sticky;top:72px;max-height:calc(100vh - 84px);overflow:auto}
.fields{display:grid;grid-template-columns:repeat(auto-fit,minmax(220px,1fr));gap:16px}label{font-weight:600}
.tech{font-size:11px;background:var(--bg);border-radius:4px;padding:1px 6px;color:var(--mut);float:right}
input,select{display:block;width:100%;margin:5px 0 3px;padding:9px 11px;font:inherit;color:inherit;background:#fff;border:1px solid #8cc3ac;border-radius:6px;transition:box-shadow .2s}
input:focus,select:focus{outline:0;border-color:var(--blue);box-shadow:0 0 0 3px #1d4ed833}.bad input{border-color:var(--red);background:#fff6f7}.err{color:var(--red)}.warn{color:var(--amber)}
button{position:relative;overflow:hidden;border:1px solid var(--line);border-radius:6px;padding:10px 14px;margin-top:8px;font:600 14px 'Public Sans',sans-serif;background:#fff;color:var(--ink);cursor:pointer;transition:background .2s}
button:hover{background:#edf2ff}button.go{background:var(--blue);border-color:var(--blue);color:#fff;padding:12px}button.go:hover{background:#173fae}button:disabled{opacity:.45;cursor:not-allowed}button:focus-visible,a:focus-visible{outline:3px solid #6d93f5}aside button{width:100%}
.rip{position:absolute;width:20px;height:20px;border-radius:50%;background:#7fa0ff;pointer-events:none;animation:rip .5s forwards}@keyframes rip{from{opacity:.6}to{opacity:0;transform:scale(16)}}
.pill{display:inline-block;padding:4px 10px;border-radius:20px;font-weight:700;background:#fdf1d8;color:var(--amber)}.pill.ok{background:#e1f4ec;color:var(--green)}
svg{display:block;width:100%;margin:8px 0}svg path{fill:none;stroke:var(--line);stroke-width:14}svg .v{stroke:var(--blue);stroke-dasharray:0 100;transition:stroke-dasharray 1s ease}svg line{stroke:var(--red);stroke-width:3}svg text{font:700 26px 'Public Sans';text-anchor:middle;fill:var(--ink)}
dl{display:grid;grid-template-columns:1fr auto;gap:4px;border-top:1px solid var(--line);padding-top:10px;margin:10px 0}dd{margin:0;font-weight:600}.old svg,.old dl,.old .pill{opacity:.3}.old::before{content:"Saisie modifiée : relancez la prédiction.";color:var(--red);font-weight:600;display:block;margin-bottom:8px}
.scroll{overflow-x:auto}table{width:100%;border-collapse:collapse;white-space:nowrap}th,td{text-align:right;padding:10px;border-bottom:1px solid var(--line);font-variant-numeric:tabular-nums}th{color:var(--mut);font-weight:600;background:var(--bg)}th:first-child,td:first-child{text-align:left}#tm tr{cursor:pointer}#tm tr:hover{background:#f3f6ff}#tm tr.sel{background:#eaf0ff;box-shadow:inset 3px 0 var(--blue)}
.mini{position:relative;width:180px;height:8px;background:var(--line);border-radius:4px;display:inline-block}.mini i{display:block;height:100%;background:var(--blue);border-radius:4px}.mini b{position:absolute;top:-4px;height:16px;border-left:2px solid var(--red)}
#bar{position:fixed;top:0;left:0;height:3px;width:0;background:#60a5fa;z-index:9}#bar.on{width:90%;transition:width 3s}
#toast{position:fixed;right:16px;bottom:16px;max-width:380px;background:var(--navy);color:#fff;padding:12px 18px;border-radius:8px;opacity:0;pointer-events:none;transition:opacity .3s}#toast.on{opacity:1}
@media(max-width:900px){.grid{grid-template-columns:1fr}aside{position:static;max-height:none}nav a{display:none}}@media(prefers-reduced-motion:reduce){*{animation:none!important;transition:none!important}}
</style></head><body><div id="bar"></div>
<nav><img src="/static/badge.jpg" alt="Badge"><b>LAPD Clearance</b><a href="#dossier">Case</a><a href="#modeles">Models</a><a href="#historique">History</a></nav>
<header><h1>Crime Case Prioritization</h1><p>Clearance probability estimation (LAPD 2020–2023 data). Business cost = 3 × FN + 1 × FP. Decision-support tool under human oversight (EU AI Act) — never used to drop an investigation.</p></header>
<main><div class="card" id="kpi"></div>
<div class="grid" id="dossier"><form id="f" novalidate></form>
<aside><div class="card"><label for="mod">Model</label><select id="mod"></select><small id="etat" role="status"></small>
<button class="go" id="bp">Predict with this model</button><button id="bc">Compare all models</button><button id="bs">Load real case (test.csv)</button><button id="br">Reset</button></div>
<div class="card" id="res" aria-live="polite"></div></aside></div>
<section class="card" id="cmp" hidden></section>
<section class="card" id="modeles"><h2>Performance on test set (16,807 cases)</h2><div class="scroll"><table><thead><tr><th>Model<th>Accuracy<th>Recall<th>F1<th>ROC AUC<th>Test Cost<th>Threshold</tr></thead><tbody id="tm"></tbody></table></div><small>Click a row to select the model. LightGBM is selected via cross-validation, not test score.</small></section>
<section class="card" id="historique"><h2>Session History</h2><div class="scroll"><table><thead><tr><th>Model<th>Probability<th>Verdict<th>Offense<th>Area</tr></thead><tbody id="hist"></tbody></table></div><button id="bx">Export CSV</button></section></main><div id="toast" role="alert"></div>
<script>
const FIELDS=__F__,MODELS=__M__,$=i=>document.getElementById(i),H=[],pc=x=>(100*x).toFixed(2)+' %',num=(x,d)=>x==null?'—':x.toFixed(d);
const verdict=c=>c?'✅ Case Cleared (1)':'⏳ Case Not Cleared (0)',avis='<small>Statistical estimate: final decision belongs to the human operator.</small>';
let T;function toast(m){$('toast').textContent=m;$('toast').className='on';clearTimeout(T);T=setTimeout(()=>$('toast').className='',4000)}
$('mod').innerHTML=Object.entries(MODELS).map(([k,m])=>`<option value="${k}">${m[0]}</option>`).join('');
$('tm').innerHTML=Object.entries(MODELS).map(([k,[n,,s,a,r,f,u,c]])=>`<tr data-k="${k}"><td>${n.replace('⭐ ','')}${k=='lightgbm'?' <span class="pill">★ Retenu</span>':''}<td>${num(a,2)} %<td>${num(r,2)} %<td>${num(f,4)}<td>${num(u,4)}<td>${c.toLocaleString('en')}<td>${s}`).join('');
function choisir(k){$('mod').value=k;[...$('tm').rows].forEach(r=>r.classList.toggle('sel',r.dataset.k==k));const[n,,s,a,r,,u,c]=MODELS[k];
$('kpi').innerHTML=[['Selected Model',n.split(' (')[0]],['Accuracy',num(a,2)+' %'],['Recall',num(r,2)+' %'],['ROC AUC',num(u,4)],['Test Cost',c.toLocaleString('en')],['Decision Threshold',s]].map(([l,v])=>`<div><small>${l}</small><b>${v}</b></div>`).join('')}
$('tm').onclick=e=>{choisir(e.target.closest('tr').dataset.k);perime()};$('mod').onchange=e=>{choisir(e.target.value);perime()};
$('f').innerHTML=['Spatio-Temporal Context','Incident Details','Victim Profile'].map((t,i)=>`<div class="card"><h2>${t}</h2><div class="fields">${FIELDS.map((f,j)=>f.s!=i?'':`<div class="fld"><span class="tech">${f.n}</span><label for="c${j}">${f.label}</label>${f.opts?`<select id="c${j}">${Object.entries(f.opts).map(([v,l])=>`<option value="${v}">${v} — ${l}</option>`).join('')}</select>`:`<input id="c${j}" type="number" step="${f.dec?'any':1}">`}<small>${f.aide}</small><small id="e${j}"></small></div>`).join('')}</div></div>`).join('');
function check(){let n=0;FIELDS.forEach((f,j)=>{const el=$('c'+j),v=el.value,x=+v;let m='',w='';
if(!f.opts){if(v==='')m='Required field (number).';else if(!f.dec&&!Number.isInteger(x))m='An integer is required.';else if(x<f.lo||x>f.hi)m=`Allowed range: ${f.lo} to ${f.hi}.`;
else if(f.n=='TIME OCC'){if(x%100>59)m='Minutes must be between 00 and 59.';else w='Time: '+String(x/100|0).padStart(2,'0')+':'+String(x%100).padStart(2,'0')}
if(!m&&f.n=='AREA'&&x!=1&&x!=4)w='Area outside training data (1 and 4): prediction may be less reliable.'}
el.closest('.fld').classList.toggle('bad',!!m);$('e'+j).textContent=m||w;$('e'+j).className=m?'err':'warn';if(m)n++});
$('bp').disabled=$('bc').disabled=n>0;$('etat').textContent=n?n+' field(s) to fix before predicting.':'All 13 fields are valid.'}
const lire=()=>Object.fromEntries(FIELDS.map((f,j)=>{const v=$('c'+j).value;return[f.n,f.opts&&isNaN(v)?v:+v]}));
function vider(){$('res').className='card';$('res').innerHTML='<h2>Result</h2><small>Check the case fields, then run prediction.</small>';$('cmp').hidden=true}
function perime(){if($('res').querySelector('svg'))$('res').classList.add('old');$('cmp').hidden=true}
function remplir(d){FIELDS.forEach((f,j)=>$('c'+j).value=d?d[f.n]:f.d);check();vider()}
async function api(url,body){$('bar').className='on';try{const r=await fetch(url,body&&{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body)}),j=await r.json();
if(!r.ok)throw Error(Array.isArray(j.detail)?j.detail.map(x=>x.loc.at(-1)+' : '+x.msg).join(' ; '):j.detail);return j}catch(e){toast('Error. '+e.message)}finally{$('bar').className=''}}
$('bp').onclick=async()=>{const d=lire(),r=await api('/api/predict',{modele:$('mod').value,dossier:d});if(!r)return;const m=MODELS[r.cle],arc='M16 100A84 84 0 0 1 184 100';
$('res').className='card';$('res').innerHTML=`<span class="pill ${r.classe?'ok':''}">${verdict(r.classe)}</span><svg viewBox="0 0 200 112" role="img" aria-label="Probability ${pc(r.proba)}"><path d="${arc}"/><path class="v" pathLength="100" d="${arc}"/><line x1="4" x2="30" y1="100" y2="100" transform="rotate(${180*r.seuil} 100 100)"/><text x="100" y="98">${pc(r.proba)}</text></svg><p>${Math.abs(100*(r.proba-r.seuil)).toFixed(1)} points ${r.classe?'above':'below'} threshold (red line: ${r.seuil})</p><dl><dt>Model<dd>${r.nom.split(' (')[0]}<dt>Accuracy<dd>${num(m[3],2)} %<dt>Recall<dd>${num(m[4],2)} %<dt>F1-score<dd>${num(m[5],4)}<dt>Test Cost<dd>${m[7]}</dl>${avis}`;
setTimeout(()=>$('res').querySelector('.v').style.strokeDasharray=100*r.proba+' 100',50);$('res').scrollIntoView({block:'nearest'});
H.unshift([r.nom,pc(r.proba),r.classe?'Élucidée':'Non élucidée',d['Crm Cd'],d.AREA]);$('hist').innerHTML=H.map(l=>'<tr><td>'+l.join('<td>')).join('')};
$('bc').onclick=async()=>{const l=await api('/api/compare',lire());if(!l)return;const ok=l.filter(r=>!r.erreur);$('cmp').hidden=false;
$('cmp').innerHTML=`<h2>${ok.filter(r=>r.classe).length} model(s) out of ${ok.length} available predict 'Cleared'</h2><div class="scroll"><table><tr><th>Model<th>Probability & Threshold<th>Value<th>Threshold<th>Verdict</tr>${l.map(r=>`<tr><td>${r.nom}`+(r.erreur?'<td colspan="4">Unavailable':`<td><span class="mini"><i style="width:${100*r.proba}%"></i><b style="left:${100*r.seuil}%"></b></span><td>${pc(r.proba)}<td>${r.seuil}<td>${verdict(r.classe)}`)).join('')}</table></div>${avis}`;$('cmp').scrollIntoView({block:'nearest'})};
$('bs').onclick=async()=>{const r=await api('/api/sample');if(!r)return;remplir(r.dossier);toast('Real case loaded from test.csv');if(r.reel!=null)$('etat').textContent='Actual observed outcome: '+verdict(r.reel)};
$('br').onclick=()=>remplir();
$('bx').onclick=()=>{if(!H.length)return toast('No predictions to export.');const a=document.createElement('a');a.href=URL.createObjectURL(new Blob(['\ufeffModele;Probabilite;Verdict;Infraction;Zone\n'+H.map(l=>l.join(';')).join('\n')],{type:'text/csv'}));a.download='session_history.csv';a.click()};
document.addEventListener('pointerdown',e=>{const b=e.target.closest('button:not(:disabled)');if(!b)return;const s=document.createElement('span'),r=b.getBoundingClientRect();s.className='rip';s.style.left=e.clientX-r.left-10+'px';s.style.top=e.clientY-r.top-10+'px';b.append(s);setTimeout(()=>s.remove(),500)});
$('f').oninput=()=>{check();perime()};$('f').onsubmit=e=>e.preventDefault();choisir('lightgbm');remplir();
</script></body></html>"""

@app.get("/", response_class=HTMLResponse)
def index():
    return PAGE.replace("__F__", json.dumps(FIELDS)).replace("__M__", json.dumps(MODELS))

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8501)
