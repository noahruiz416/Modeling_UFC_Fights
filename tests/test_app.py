"""Runs the script in app/index.html under node with a stub of the DOM."""
import json
import shutil
import subprocess
from pathlib import Path

import pytest

APP = Path(__file__).parent.parent / "app"
pytestmark = pytest.mark.skipif(not (APP / "fighters.json").exists() or not shutil.which("node"),
                                reason="needs node and python -m ufcdata update")
PAGE = r"""
const fs=require('fs'),vm=require('vm'),[,app,cfg]=process.argv,{files,picks,now,protocol,swap,queries}=JSON.parse(cfg),els={};
const el=()=>({textContent:'',innerHTML:'',value:'',hidden:false,style:{setProperty(){}},children:[],clientWidth:0,dataset:{},
  addEventListener(type,handler){this[type]=handler},setAttribute(){},removeAttribute(){},closest:()=>null});
const get=id=>els[id]??=el(),D=Date,off=now?D.parse(now)-D.now():0;
class Later extends D{constructor(...a){a.length?super(...a):super(D.now()+off)}static now(){return D.now()+off}}
const x={console,Blob,setTimeout,clearTimeout,Date:Later,location:{hash:'',protocol},addEventListener(){},ResizeObserver:class{observe(){}},
  localStorage:{getItem:()=>JSON.stringify(picks||{})},document:{getElementById:get,querySelectorAll:()=>[],activeElement:null},
  fetch:async f=>({ok:files[f]!==false,json:async()=>files[f]??JSON.parse(fs.readFileSync(app+'/'+f))})};
x.window=x;vm.createContext(x);process.on('unhandledRejection',e=>{console.error(e);process.exit(1)});
const html=fs.readFileSync(app+'/index.html','utf8');
vm.runInContext(fs.readFileSync(app+'/predict.js','utf8')+html.split('<script>').pop().split('</script>')[0],x);
setTimeout(()=>{
  const result=Object.fromEntries(Object.entries(els).map(([k,e])=>[k,e.innerHTML||e.textContent]));
  result.ready=get('swap').disabled===false;
  if(swap){
    const state=()=>[get('matchup').dataset.red,get('mine').hidden,get('pickorder').hidden];
    result.order=[state()];
    for(let i=0;i<2;i++){get('swap').click();result.order.push(state())}
  }
  if(queries){
    const search=get('boutquery');
    result.searches=queries.map(query=>{
      search.value=query;
      search.input();
      return {message:get('cardnote').textContent,html:get('bouts').innerHTML,browsing:!get('chips').hidden};
    });
  }
  console.log(JSON.stringify(result));
},1500)"""


def page(files=None, picks=None, now=None, *, protocol="http:", swap=False, queries=None) -> dict:
    cfg = json.dumps({"files": files or {}, "picks": picks, "now": now, "protocol": protocol, "swap": swap,
                      "queries": queries})
    r = subprocess.run(["node", "-e", PAGE, str(APP), cfg], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    return json.loads(r.stdout)


def test_the_app_still_opens_when_every_saved_card_is_over():
    p = page(now="2050-01-01T12:00:00Z")
    assert "No upcoming fights" in p["cardnote"]
    assert p["na"] and p["nb"] and p["pa"].endswith("%") and p["built"].startswith("Results through")


def test_the_app_opens_without_any_picks_from_other_apps():
    same = {"n": 0, "from": None, "cards": 0, "card_fights": 0, "app": 0, "v3": 0, "odds": 0, "odds_n": 0}
    p = page({"compare.json": [{"same": same, "published": []}]})
    assert "NaN" not in p["apptab"] and p["built"].startswith("Results through")


def test_my_picks_follow_the_fighter():
    """Corners can swap after a pick is saved, and a pick can be a fighter given less than 50%."""
    pick = lambda cid, side, pct: {"cid": cid, "date": "2030-01-10", "event": "E", "a": "Ann A", "b": "Bea B", "side": side,
                                   "pct": pct, "stake": 0, "odds": None, "v3": .5, "market": None, "apps": {}}
    live = lambda cid, red, blue: ["2030-01-10", "E", cid, red, blue, .5, .5, None, None, None, 1.0]
    p = page({"live.json": [live("1", "Bea B", "Ann A"), live("2", "Ann A", "Bea B"), live("3", "Ann A", "Cat C")]},
             {"1": pick("1", "a", 60), "2": pick("2", "a", 40), "3": pick("3", "a", 60)})
    assert "<td>You</td><td>1 of 2</td>" in p["livetab"]  # wrong, right, and a replaced opponent
    assert p["melist"].count("Wrong") == 1 and p["melist"].count("Right") == 1 and "No winner" in p["melist"]


def test_live_results_failure_does_not_block_predictions():
    p = page({"live.json": False})
    assert p["pa"].endswith("%") and p["pb"].endswith("%")
    assert "unavailable" in p["livenote"]


def test_opening_the_file_explains_how_to_serve_the_snapshot():
    p = page(protocol="file:")
    assert not p["ready"]
    assert "http.server" in p["say"] and "localhost:8080" in p["say"]


def test_failed_startup_keeps_the_matchup_disabled():
    p = page({"fighters.json": False})
    assert not p["ready"] and "reload" in p["say"]


def test_swapping_a_card_fight_tracks_the_corner_and_explains_the_hidden_form():
    cards = json.loads((APP / "cards.json").read_text())
    if not cards:
        pytest.skip("needs a scheduled card")
    p = page(now=cards[0]["date"][:4] + "-01-01T00:00:00Z", swap=True)
    assert p["ready"]
    assert p["order"] == [["a", False, True], ["b", True, False], ["a", False, True]]


def test_card_search_groups_fights_and_ignores_headliner_names_in_event_titles():
    # Reuse existing fighter IDs so the matchup panel can render the first fixture.
    fighters = json.loads((APP / "fighters.json").read_text())[:2]
    bout = dict(a_id=fighters[0]["id"], b_id=fighters[1]["id"], a="One", b="Two",
                weight_class="Flyweight", rounds=3, p=0.6, limit=125)
    cards = [
        dict(event="Unannounced", date="2030-01-01", fights=[]),
        dict(event="UFC 400: One vs. Two", date="2030-01-02", fights=[dict(bout, cid="1")]),
        dict(event="UFC 401: José vs. Roy", date="2030-01-09", fights=[
            dict(bout, cid="2", a="José", b="Roy"), dict(bout, cid="3", a="Lee", b="Four")]),
    ]
    p = page({"cards.json": cards}, now="2029-12-31T12:00:00Z",
             queries=["jose", "401 flyweight", "flyweight", "no such fighter", ""])
    fighter, event, division, empty, restored = p["searches"]
    assert "1 fight on 1 card" in fighter["message"] and 'data-cid="2"' in fighter["html"]
    assert "2 fights on 1 card" in event["message"]
    assert "3 fights on 2 cards" in division["message"] and division["html"].count("<h3>") == 2
    assert not empty["html"] and "No matching fights" in empty["message"]
    assert restored["browsing"] and restored["html"] == p["bouts"]
