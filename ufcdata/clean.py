"""Turn the raw CSVs into typed, joined tables keyed by stable ids."""
import re
import unicodedata

import pandas as pd

# Bout names that differ from the fighter's profile name beyond punctuation and suffixes.
# Each was checked against the profile's weight class.
ALIASES = {
    "Ben Johnston": "Benjamin Donovan Johnston",
    "Cam Nelson": "Cameron Nelson",
    "Hector Santiago": "Hector de Sousa Santiago",
    "Ilimbek Akylbek": "Ilimbek Akylbek Uulu",
    "Joe Kropschot": "Joseph Kropschot",
    "Mahammadali Osmanli": "Mehemmedeli Osmanli",
    "Matthieu Letho-Duclos": "Matthieu Duclos",
    "Nick Galanti": "Nicholas Galanti",
    "Patricio Pitbull": "Patricio Freire",
    "Rafael Cerquiera": "Rafael Cerqueira",
    "Shem Rock": "Shaqueme Rock",
    "Zach Reese": "Zachary Reese",
}

WEIGHT_LIMITS = {
    "Strawweight": 115, "Flyweight": 125, "Bantamweight": 135, "Featherweight": 145,
    "Lightweight": 155, "Welterweight": 170, "Middleweight": 185, "Light Heavyweight": 205,
    "Heavyweight": 265,
}
_CLASSES = ["Light Heavyweight", "Super Heavyweight", "Heavyweight", "Middleweight",
            "Welterweight", "Lightweight", "Featherweight", "Bantamweight", "Flyweight",
            "Strawweight", "Catch Weight", "Open Weight"]

STRIKE_COLS = {"SIG.STR.": "sig", "TOTAL STR.": "total", "TD": "td", "HEAD": "head",
               "BODY": "body", "LEG": "leg", "DISTANCE": "distance", "CLINCH": "clinch",
               "GROUND": "ground"}
COUNT_COLS = {"KD": "kd", "SUB.ATT": "sub_att", "REV.": "rev"}
STAT_COLS = (list(COUNT_COLS.values()) + ["ctrl_seconds"]
             + [f"{s}_{x}" for s in STRIKE_COLS.values() for x in ("landed", "attempted")])

_JUDGE = re.compile(r"\s*(.*?)\s*(\d{2}) - (\d{2})\.")


def _id(url: pd.Series) -> pd.Series:
    return url.str.rsplit("/", n=1).str[-1]


def _key(name: str) -> str:
    """Comparison key: ignores accents, case, punctuation, spacing and Jr./III suffixes."""
    s = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode().lower()
    s = re.sub(r"\b(jr|sr|ii|iii|iv)\b\.?", "", s)
    return re.sub(r"[^a-z0-9]", "", s)


def _clock(s: pd.Series) -> pd.Series:
    parts = s.str.extract(r"^(\d+):(\d+)$").astype("float")
    return parts[0] * 60 + parts[1]


def duration_seconds(fmt: str, rnd: int, clock: float) -> float:
    """Total fight time. Old formats have uneven rounds, e.g. '1 Rnd + OT (12-3)'."""
    m = re.search(r"\(([\d-]+)\)", fmt or "")
    lengths = [int(x) for x in m.group(1).split("-")] if m else []
    if rnd == 1:
        return clock
    if len(lengths) < rnd - 1:
        return float("nan")
    return sum(lengths[: rnd - 1]) * 60 + clock


def parse_weight_class(raw: str) -> dict:
    wc = next((c for c in _CLASSES if c in raw), None)
    if "Tournament" in raw:
        title = "tournament"
    elif "BMF" in raw:
        title = "bmf"
    elif "Interim" in raw:
        title = "interim"
    elif "Title" in raw or "Superfight Championship" in raw:
        title = "undisputed"
    else:
        title = None
    return {
        "weight_class": wc,
        "weight_limit_lbs": WEIGHT_LIMITS.get(wc),
        "is_womens": "Women's" in raw,
        "title_type": title,
        "is_title_fight": title in ("undisputed", "interim"),
    }


def method_group(m: str) -> str:
    if m.startswith("Decision"):
        return "Decision"
    if "TKO" in m:
        return "KO/TKO"
    if m in ("Submission", "DQ"):
        return m
    return "Other"


def _judge_name(raw: str, fighters: tuple) -> str | None:
    """Strip deduction notes glued to the front: 'Point Deducted: Low Blows by SmithCecil Peoples'."""
    if "Deducted:" in raw:
        raw = raw.rsplit(" by ", 1)[-1]
        lasts = [re.sub(r" (Jr\.?|II|III)$", "", n).split()[-1] for n in fighters]
        for last in sorted(lasts + ["Each Fighter"],
                           key=len, reverse=True):
            if raw.startswith(last):
                raw = raw[len(last):]
                break
    return raw.strip() or None


def clean_fighters(raw: dict) -> pd.DataFrame:
    t = raw["ufc_fighter_tott"].drop_duplicates("URL")
    d = raw["ufc_fighter_details"].drop_duplicates("URL")
    ht = t["HEIGHT"].str.extract(r"(\d+)' (\d+)").astype("float")
    out = pd.DataFrame({
        "fighter_id": _id(t["URL"]),
        "name": t["FIGHTER"],
        "nickname": t["URL"].map(d.set_index("URL")["NICKNAME"]),
        "height_in": ht[0] * 12 + ht[1],
        "reach_in": t["REACH"].str.extract(r"(\d+(?:\.\d+)?)")[0].astype("float"),
        "stance": t["STANCE"].where(t["STANCE"] != "--"),
        "dob": pd.to_datetime(t["DOB"], format="%b %d, %Y", errors="coerce"),
        # Latest listed weight, NOT weight at the time of any given fight.
        "listed_weight_lbs": t["WEIGHT"].str.extract(r"(\d+)")[0].astype("float"),
    })
    return out.reset_index(drop=True)


class _Resolver:
    """Map a bout name to a fighter id. The source only gives names, and names collide."""

    def __init__(self, fighters: pd.DataFrame):
        self.exact, self.loose = {}, {}
        for fid, name, wt, dob in zip(fighters.fighter_id, fighters.name, fighters.listed_weight_lbs,
                                      fighters.dob):
            self.exact.setdefault(name, []).append((fid, wt, dob))
            self.loose.setdefault(_key(name), []).append((fid, wt, dob))
        self.created: dict[str, str] = {}
        self.ambiguous: set[str] = set()

    def __call__(self, name: str, limit, date: pd.Timestamp) -> str:
        alias = ALIASES.get(name, name)
        cands = (self.exact.get(name) or self.exact.get(alias) or self.loose.get(_key(alias)))
        if not cands:
            fid = f"unlisted-{_key(name)}"
            self.created[fid] = name
            return fid
        if len(cands) == 1:
            return cands[0][0]
        # Two fighters share the name (e.g. both Bruno Silvas): take the closest weight, among those
        # of fighting age. The older Jean Silva was 46 when the younger one moved up a class.
        self.ambiguous.add(name)
        cands = [c for c in cands if pd.isna(c[2]) or 18 <= (date - c[2]).days / 365.25 <= 45] or cands
        if pd.isna(limit):
            limit = 155
        return min(cands, key=lambda c: abs(c[1] - limit) if pd.notna(c[1]) else 999)[0]


def clean(raw: dict) -> tuple[dict[str, pd.DataFrame], dict]:
    """Return (tables, quality report)."""
    report = {}
    ev = raw["ufc_event_details"].drop_duplicates("URL")
    events = pd.DataFrame({
        "event_id": _id(ev["URL"]), "event": ev["EVENT"],
        "date": pd.to_datetime(ev["DATE"], format="%B %d, %Y"), "location": ev["LOCATION"],
    })

    # ---- fights ----
    r = raw["ufc_fight_results"].copy()
    # The same two names can meet twice on one card (Sakuraba-Silveira, 1997).
    r["occurrence"] = r.groupby(["EVENT", "BOUT"]).cumcount()
    r = r.merge(events.rename(columns={"event": "EVENT"}), on="EVENT", how="left")
    undated = r["date"].isna()
    known = set(r.loc[~undated, "URL"])
    # Renamed events leave a second, undated copy of every fight behind.
    report["duplicate_fights_dropped"] = int((undated & r["URL"].isin(known)).sum())
    lost = r[undated & ~r["URL"].isin(known)]
    report["undated_fights_dropped"] = [f"{e}: {b}" for e, b in zip(lost["EVENT"], lost["BOUT"])]
    r = r[~undated].drop_duplicates("URL").reset_index(drop=True)
    r["card_position"] = r.groupby("event_id").cumcount() + 1  # 1 = main event

    fighters = clean_fighters(raw)
    resolve = _Resolver(fighters)
    names = r["BOUT"].str.split(" vs. ", n=1, expand=True)
    wc = pd.DataFrame([parse_weight_class(x) for x in r["WEIGHTCLASS"]])
    ids = [[resolve(*x) for x in zip(names[i], wc["weight_limit_lbs"], r["date"])] for i in (0, 1)]

    outcome = r["OUTCOME"]
    unexpected = set(outcome) - {"W/L", "L/W", "D/D", "NC/NC"}
    if unexpected:
        raise ValueError(f"Unexpected OUTCOME values: {unexpected}")
    f = pd.DataFrame({
        "fight_id": _id(r["URL"]), "event_id": r["event_id"], "event": r["EVENT"],
        "date": r["date"], "card_position": r["card_position"],
        "fighter_1_id": ids[0], "fighter_1": names[0],
        "fighter_2_id": ids[1], "fighter_2": names[1],
        "result": outcome.map({"W/L": "win", "L/W": "win", "D/D": "draw", "NC/NC": "no_contest"}),
    })
    f["winner_id"] = f["fighter_1_id"].where(outcome == "W/L",
                                             f["fighter_2_id"].where(outcome == "L/W"))
    f["winner"] = f["fighter_1"].where(outcome == "W/L", f["fighter_2"].where(outcome == "L/W"))
    f = pd.concat([f, wc], axis=1)
    f["method"] = r["METHOD"].map(method_group)
    f["method_raw"] = r["METHOD"]
    is_dec = f["method"] == "Decision"
    f["finish_detail"] = r["DETAILS"].where(~is_dec)
    f["round"] = r["ROUND"].astype(int)
    f["round_time_seconds"] = _clock(r["TIME"])
    f["duration_seconds"] = [duration_seconds(a, b, c) for a, b, c in
                             zip(r["TIME FORMAT"], f["round"], f["round_time_seconds"])]
    f["scheduled_rounds"] = r["TIME FORMAT"].str.extract(r"\(([\d-]+)\)")[0].str.count("-") + 1
    f["time_format"] = r["TIME FORMAT"]
    f["referee"] = r["REFEREE"]

    if resolve.created:
        extra = pd.DataFrame({"fighter_id": list(resolve.created),
                              "name": list(resolve.created.values())})
        fighters = pd.concat([fighters, extra], ignore_index=True)
    report["fighters_without_profile"] = sorted(resolve.created.values())
    report["shared_names_resolved_by_weight"] = sorted(resolve.ambiguous)

    # ---- judges: the source always prints "loser - winner" ----
    judges = []
    for fid, res, d, n1, n2 in zip(f.fight_id[is_dec], f.result[is_dec],
                                   r["DETAILS"][is_dec].fillna(""), names[0][is_dec],
                                   names[1][is_dec]):
        if res == "win":
            judges += [(fid, _judge_name(j, (n1, n2)), int(w), int(l))
                       for j, l, w in _JUDGE.findall(d)]
    judges = pd.DataFrame(judges, columns=["fight_id", "judge", "winner_points", "loser_points"])

    # ---- per-round stats ----
    s = raw["ufc_fight_stats"].dropna(subset=["ROUND", "FIGHTER"]).copy()
    s["occurrence"] = s.groupby(["EVENT", "BOUT", "ROUND", "FIGHTER"]).cumcount()
    link = r[["EVENT", "BOUT", "occurrence"]].assign(
        fight_id=f.fight_id, date=f.date, fighter_1=f.fighter_1, id_1=f.fighter_1_id,
        id_2=f.fighter_2_id)
    s = s.merge(link, on=["EVENT", "BOUT", "occurrence"], how="inner").reset_index(drop=True)
    first = s["FIGHTER"] == s["fighter_1"]
    rounds = pd.DataFrame({
        "fight_id": s["fight_id"], "date": s["date"],
        "round": s["ROUND"].str.extract(r"(\d+)")[0].astype(int),
        "fighter_id": s["id_1"].where(first, s["id_2"]), "fighter": s["FIGHTER"],
        "opponent_id": s["id_2"].where(first, s["id_1"]),
    })
    for src, dst in COUNT_COLS.items():
        rounds[dst] = pd.to_numeric(s[src], errors="coerce")
    rounds["ctrl_seconds"] = _clock(s["CTRL"])  # '--' (not tracked) stays null, not 0
    for src, dst in STRIKE_COLS.items():
        p = s[src].str.extract(r"(\d+) of (\d+)").astype("float")
        rounds[f"{dst}_landed"], rounds[f"{dst}_attempted"] = p[0], p[1]

    # ---- one row per fighter per fight, with own and opponent totals ----
    totals = rounds.groupby(["fight_id", "fighter_id"])[STAT_COLS].sum(min_count=1).reset_index()
    sides = []
    base = ["fight_id", "event_id", "event", "date", "weight_class", "is_title_fight", "result",
            "winner_id", "method", "round", "duration_seconds"]
    for me, opp in ((1, 2), (2, 1)):
        side = f[base].copy()
        side["fighter_id"], side["fighter"] = f[f"fighter_{me}_id"], f[f"fighter_{me}"]
        side["opponent_id"], side["opponent"] = f[f"fighter_{opp}_id"], f[f"fighter_{opp}"]
        sides.append(side)
    ff = pd.concat(sides, ignore_index=True)
    won = ff["winner_id"] == ff["fighter_id"]
    ff["result"] = ff["result"].where(ff["result"] != "win", won.map({True: "win", False: "loss"}))
    ff = ff.drop(columns="winner_id").merge(totals, on=["fight_id", "fighter_id"], how="left")
    ff = ff.merge(totals.rename(columns={"fighter_id": "opponent_id",
                                         **{c: f"opp_{c}" for c in STAT_COLS}}),
                  on=["fight_id", "opponent_id"], how="left")
    ff = ff.sort_values(["date", "fight_id", "fighter_id"]).reset_index(drop=True)

    f["has_stats"] = f["fight_id"].isin(ff.loc[ff["sig_landed"].notna(), "fight_id"])
    f = f.sort_values(["date", "card_position"], ascending=[False, True]).reset_index(drop=True)
    report.update(
        events=len(events), fights=len(f), fighters=len(fighters),
        fights_without_stats=int((~f.has_stats).sum()),
        first_date=str(f.date.min().date()), last_date=str(f.date.max().date()),
    )
    tables = {"events": events, "fighters": fighters, "fights": f, "rounds": rounds,
              "fighter_fights": ff, "judge_scores": judges}
    return tables, report
