"""
Lag en interaktiv kartviser for alle cachede turer: fasit, WLS, lost koblet og tett
koblet NavEKF15, med nedtrekksliste for a bytte tur. Det tett koblede filteret kjores som i
innsendingen til Kaggle (make_submission.py --base --smoother): fase, klokketilstander, basestasjon,
to runder og glatting forover og bakover.

    python sdc2023_ekf/make_map_viewer.py [--workers 11] [--limit N]

Resultat: sdc2023_ekf/kart/index.html (apne i nettleser) + en datafil per tur i
sdc2023_ekf/kart/data/. Datafilene lastes forst nar turen velges.
"""
import argparse
import glob
import json
import os

# En traad per arbeidsprosess i matriseregningen (se sweep_tc.py). Ma settes for numpy importeres.
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

from concurrent.futures import ProcessPoolExecutor  # noqa: E402

import numpy as np  # noqa: E402

import dgnss  # noqa: E402
import sdc2023 as sdc  # noqa: E402
import sdc2023_tc as tc  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "kart")
ROOT = os.path.join(sdc.REPO, "smartphone-decimeter-2023", "sdc2023", "train")


def _stats(h):
    h = h[np.isfinite(h)]
    return [round(float(np.percentile(h, 50)), 2), round(float(np.percentile(h, 95)), 2), round(float(sdc.gsdc_score(h)), 2)]


def _latlon(deg):
    """[lat0, lon0, lat1, lon1, ...] med 7 desimaler (ca. 1 cm)."""
    return [round(float(v), 7) for v in deg[:, :2].ravel()]


def _err(h):
    return [None if not np.isfinite(v) else round(float(v), 2) for v in h]


def job(a):
    trip, phone = a
    P, S = tc.load_trip(ROOT, trip, phone)
    try:  # basestasjonskorreksjon; malinger uten korreksjon beholdes ukorrigert (som make_submission.py)
        S = dgnss.with_base(ROOT, trip, phone, P, S, keep_uncorrected=True)
        base = True
    except Exception:  # manglende basedata - turen kjores uten korreksjon
        base = False
    E0 = sdc.evaluate(P, sdc.run_filter(P))
    # som make_submission.py --base --smoother: forover og bakover, andre runde silt mot den glattede losningen
    E1 = sdc.evaluate(P, tc.run_smoother_tc(P, S, None, n_pass=int(tc._params(S, None)[0]["nPass"])))
    tid = f"{trip}__{phone}"
    data = dict(id=tid, trip=trip, phone=phone,
                t=[round(float(v), 1) for v in E0["tg"]],
                ref=_latlon(E0["ref_deg"]), wls=_latlon(E0["wls_deg"]),
                loose=_latlon(E0["ekf_deg"]), tight=_latlon(E1["ekf_deg"]),
                e_wls=_err(E0["h_wls"]), e_loose=_err(E0["h_ekf"]), e_tight=_err(E1["h_ekf"]))
    with open(os.path.join(OUT, "data", tid + ".js"), "w", encoding="utf-8") as f:
        f.write("window.tripLoaded(" + json.dumps(data, separators=(",", ":")) + ");")
    return dict(id=tid, trip=trip, phone=phone, n=len(E0["tg"]), base=base,
                wls=_stats(E0["h_wls"]), loose=_stats(E0["h_ekf"]), tight=_stats(E1["h_ekf"]))


HTML = r"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<title>NavEKF15 on SDC2023 – map viewer</title>
<link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css">
<script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js"></script>
<style>
html,body{height:100%;margin:0;font:13px system-ui,sans-serif}
#bar{position:absolute;top:0;left:0;right:0;height:44px;display:flex;gap:8px;align-items:center;padding:0 10px;
     background:#fff;border-bottom:1px solid #ccc;z-index:1000;box-sizing:border-box}
#bar select,#bar button{font:inherit;padding:4px 6px}
#trip{flex:1;min-width:0}
#map{position:absolute;top:44px;bottom:0;left:0;right:0}
#status{color:#666;white-space:nowrap}
.legend{background:#fff;padding:10px 14px;font-size:16px;line-height:1.5;box-shadow:0 1px 4px rgba(0,0,0,.3);border-radius:4px}
.legend span{display:inline-block;width:18px;height:4px;margin-right:8px;vertical-align:middle}
.legend table{border-collapse:collapse}.legend td,.legend th{padding:2px 10px 2px 0;text-align:right}
.legend td:first-child,.legend th:first-child{text-align:left}
.legend .title{font-weight:bold;font-size:17px;margin-bottom:6px}.legend .note{color:#555;font-size:14px;margin-top:6px}
/* Leaflet setter 12px selv i kontrollene, sa teksten i boksen for kartlag maa overstyres. */
.leaflet-control-layers{font-size:16px;line-height:1.6}
.leaflet-control-layers-list{margin:4px 0}
.leaflet-control-layers label{font-size:16px}
.leaflet-control-layers-selector{width:16px;height:16px;margin-right:4px;vertical-align:-3px}
.leaflet-control-layers-separator{margin:6px 0}
</style></head><body>
<div id="bar">
  <button id="prev" title="Previous trip">&#9664;</button>
  <select id="trip" title="Select trip"></select>
  <button id="next" title="Next trip">&#9654;</button>
  <label>Phone <select id="phone"></select></label>
  <label>Sort <select id="sort">
    <option value="name">date</option>
    <option value="tight">score, tightly coupled (best first)</option>
    <option value="worst">score, tightly coupled (worst first)</option>
    <option value="gain">gain from loose to tight (largest first)</option>
  </select></label>
  <span id="status"></span>
</div>
<div id="map"></div>
<script src="trips.js"></script>
<script>
var SOL = [  // nokkel i dataene, navn, farge, tegnes som linje, punkter synlige fra start
  {k:'wls',   name:'WLS',                       color:'#d1242f', line:false, pts:true},
  {k:'loose', name:'EKF loosely coupled',           color:'#1f6feb', line:true,  pts:false},
  {k:'tight', name:'EKF tightly coupled (base, two passes, smoother)', color:'#1a7f37', line:true,  pts:false}];

var map = L.map('map', {maxZoom: 21});
// Flisene er skarpe til zoom 19; lenger inn forstorres de, sa forskjeller under en meter blir synlige.
var esri = L.tileLayer('https://server.arcgisonline.com/ArcGIS/rest/services/World_Street_Map/MapServer/tile/{z}/{y}/{x}',
    {attribution:'Tiles &copy; Esri', maxNativeZoom:19, maxZoom:21}).addTo(map);
var esriSat = L.tileLayer('https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}',
    {attribution:'Tiles &copy; Esri', maxNativeZoom:19, maxZoom:21});
L.control.scale({imperial:false}).addTo(map);

// Ett fast lag per losning: innholdet byttes ut nar en ny tur velges, sa av/pa-valgene i menyen beholdes.
var groups = {}, overlays = {};
groups.ref = L.layerGroup().addTo(map); overlays['Ground truth'] = groups.ref;
SOL.forEach(function(s){
  if (s.line) { groups[s.k+'_l'] = L.layerGroup().addTo(map); overlays[s.name] = groups[s.k+'_l']; }
  groups[s.k+'_p'] = L.layerGroup(); if (s.pts) groups[s.k+'_p'].addTo(map);
  overlays[s.name + ' (points, click for error)'] = groups[s.k+'_p'];
});
L.control.layers({'Esri streets':esri, 'Esri satellite':esriSat}, overlays, {collapsed:false}).addTo(map);

var legend = L.control({position:'bottomleft'});
legend.onAdd = function(){ this._div = L.DomUtil.create('div','legend'); return this._div; };
legend.addTo(map);

function pairs(flat){ var o=[]; for (var i=0;i<flat.length;i+=2) o.push([flat[i],flat[i+1]]); return o; }
var renderer = L.canvas({padding:0.5});

window.tripLoaded = function(d){
  Object.keys(groups).forEach(function(k){ groups[k].clearLayers(); });
  var ref = pairs(d.ref);
  var refLine = L.polyline(ref, {color:'#000', weight:3, opacity:0.9}).addTo(groups.ref);
  SOL.forEach(function(s){
    var ll = pairs(d[s.k]), err = d['e_'+s.k];
    if (s.line) L.polyline(ll, {color:s.color, weight:2.5, opacity:0.9}).addTo(groups[s.k+'_l']);
    for (var i=0;i<ll.length;i++){
      if (err[i] === null) continue;
      L.circleMarker(ll[i], {renderer:renderer, radius:3.5, color:s.color, weight:1, fillOpacity:0.6})
        .bindPopup(s.name + '<br>t=' + d.t[i].toFixed(1) + ' s<br>error vs ground truth: ' + err[i].toFixed(2) + ' m')
        .addTo(groups[s.k+'_p']);
    }
  });
  map.fitBounds(refLine.getBounds(), {padding:[20,20]});
  var m = TRIPS.filter(function(x){ return x.id === d.id; })[0];
  var rows = SOL.map(function(s){ var v = m[s.k];
    return '<tr><td><span style="background:'+s.color+'"></span>'+s.name+'</td><td>'+v[0].toFixed(2)+'</td><td>'+v[1].toFixed(2)+'</td><td><b>'+v[2].toFixed(2)+'</b></td></tr>'; }).join('');
  legend._div.innerHTML = '<div class="title">'+d.trip+' / '+d.phone+'</div>' +
    '<table><tr><th><span style="background:#000"></span>Ground truth</th><th>P50</th><th>P95</th><th>Score</th></tr>'+rows+'</table>' +
    '<div class="note">Horizontal error vs ground truth in metres ('+m.n+' epochs). Score = mean of P50 and P95.' +
    (m.base === false ? '<br>No base station data for this trip: the tightly coupled filter is run without it.' : '') + '</div>';
  document.getElementById('status').textContent = '';
};

var selTrip = document.getElementById('trip'), selPhone = document.getElementById('phone'), selSort = document.getElementById('sort');
function load(id){
  document.getElementById('status').textContent = 'loading ...';
  var old = document.getElementById('tripdata'); if (old) old.remove();
  var sc = document.createElement('script'); sc.id = 'tripdata'; sc.src = 'data/' + id + '.js';
  sc.onerror = function(){ document.getElementById('status').textContent = 'no data found for ' + id; };
  document.body.appendChild(sc);
  try { localStorage.setItem('kart_tur', id); } catch(e){}
}
function fill(keep){
  var ph = selPhone.value, list = TRIPS.filter(function(x){ return ph === '' || x.phone === ph; });
  var s = selSort.value;
  list.sort(function(a,b){
    if (s === 'tight') return a.tight[2]-b.tight[2];
    if (s === 'worst') return b.tight[2]-a.tight[2];
    if (s === 'gain')  return (b.loose[2]-b.tight[2])-(a.loose[2]-a.tight[2]);
    return a.id < b.id ? -1 : 1; });
  selTrip.innerHTML = '';
  list.forEach(function(x){ var o = document.createElement('option'); o.value = x.id;
    o.textContent = x.trip + ' / ' + x.phone + '  —  tight ' + x.tight[2].toFixed(2) + ' m, loose ' + x.loose[2].toFixed(2) + ' m, WLS ' + x.wls[2].toFixed(2) + ' m';
    selTrip.appendChild(o); });
  if (keep && list.some(function(x){ return x.id === keep; })) selTrip.value = keep;
  if (selTrip.value) load(selTrip.value);
}
var phones = {}; TRIPS.forEach(function(x){ phones[x.phone] = (phones[x.phone]||0)+1; });
selPhone.innerHTML = '<option value="">all (' + TRIPS.length + ')</option>' +
  Object.keys(phones).sort().map(function(p){ return '<option value="'+p+'">'+p+' ('+phones[p]+')</option>'; }).join('');
selTrip.onchange = function(){ load(selTrip.value); };
selPhone.onchange = function(){ fill(selTrip.value); };
selSort.onchange = function(){ fill(selTrip.value); };
function step(d){ var i = selTrip.selectedIndex + d; if (i >= 0 && i < selTrip.options.length){ selTrip.selectedIndex = i; load(selTrip.value); } }
document.getElementById('prev').onclick = function(){ step(-1); };
document.getElementById('next').onclick = function(){ step(1); };
var last = null; try { last = localStorage.getItem('kart_tur'); } catch(e){}
fill(last);
</script>
</body></html>
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=11)
    ap.add_argument("--limit", type=int, default=None, help="bare de N forste turene (til testing)")
    ap.add_argument("--html-only", action="store_true", help="skriv bare index.html pa nytt (datafilene beholdes)")
    args = ap.parse_args()
    if args.html_only:
        with open(os.path.join(OUT, "index.html"), "w", encoding="utf-8") as f:
            f.write(HTML)
        print(f"Skrev {os.path.join(OUT, 'index.html')}")
        return
    os.makedirs(os.path.join(OUT, "data"), exist_ok=True)
    runs = [os.path.basename(p)[:-4].split("__") for p in sorted(glob.glob(os.path.join(sdc.REPO, "sdc2023_cache", "*.npz")))]
    if args.limit:
        runs = runs[:args.limit]
    index = []
    with ProcessPoolExecutor(args.workers) as ex:
        for k, row in enumerate(ex.map(job, runs), 1):
            index.append(row)
            print(f"[{k}/{len(runs)}] {row['trip']}/{row['phone']}: WLS {row['wls'][2]:.2f}  lost {row['loose'][2]:.2f}  tett {row['tight'][2]:.2f} m{'' if row['base'] else '  (uten base)'}", flush=True)
    with open(os.path.join(OUT, "trips.js"), "w", encoding="utf-8") as f:
        f.write("window.TRIPS = " + json.dumps(index, separators=(",", ":")) + ";")
    with open(os.path.join(OUT, "index.html"), "w", encoding="utf-8") as f:
        f.write(HTML)
    size = sum(os.path.getsize(p) for p in glob.glob(os.path.join(OUT, "data", "*.js"))) / 1e6
    print(f"\nKartviser lagret: {os.path.join(OUT, 'index.html')}  ({len(index)} turer, {size:.0f} MB data)")


if __name__ == "__main__":
    main()
