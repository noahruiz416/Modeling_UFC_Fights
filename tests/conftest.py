import pandas as pd
import pytest

from ufcdata.collect import clean, source
from ufcdata.modeling import features

U = "http://ufcstats.com/"
STAT = {"KD": "0", "SIG.STR. %": "", "TOTAL STR.": "10 of 20", "TD": "1 of 2", "TD %": "",
        "SUB.ATT": "0", "REV.": "0", "CTRL": "1:00", "HEAD": "5 of 10", "BODY": "3 of 5",
        "LEG": "2 of 5", "DISTANCE": "10 of 20", "CLINCH": "0 of 0", "GROUND": "0 of 0"}


def _raw():
    """Small hand-made source with each quirk found in the real files."""
    ev = [("E3", "March 01, 2020"), ("E2", "February 01, 2020"), ("E1", "January 01, 2020")]
    events = pd.DataFrame([{"EVENT": e, "URL": f"{U}event-details/{e}", "DATE": d, "LOCATION": "X"}
                           for e, d in ev])
    fights = [  # event, bout, outcome, class, method, round, time, format, details, id
        ("E3", "Al Ape vs. Bo Bat", "L/W", "UFC Lightweight Title Bout", "Decision - Split", "3",
         "5:00", "3 Rnd (5-5-5)", "Jo Doe 28 - 29.Al Roe 29 - 28.Ty Poe 27 - 30.", "f4"),
        ("E2", "Al Ape vs. Sam Name", "W/L", "Middleweight Bout", "KO/TKO", "2", "1:00",
         "1 Rnd + OT (12-3)", "Punch", "f3"),
        ("E1", "Bo Bat vs. Sam Name", "NC/NC", "Flyweight Bout", "Overturned", "1", "2:00",
         "3 Rnd (5-5-5)", "", "f2"),
        ("E1", "Al Ape vs. Bo Bat", "W/L", "Lightweight Bout", "Submission", "1", "4:00",
         "3 Rnd (5-5-5)", "Choke", "f1"),
        ("E1 old name", "Al Ape vs. Bo Bat", "W/L", "Lightweight Bout", "Submission", "1", "4:00",
         "3 Rnd (5-5-5)", "Choke", "f1"),
    ]
    results = pd.DataFrame([dict(zip(
        ["EVENT", "BOUT", "OUTCOME", "WEIGHTCLASS", "METHOD", "ROUND", "TIME", "TIME FORMAT",
         "DETAILS", "URL"], (*f[:-1], f"{U}fight-details/{f[-1]}"))) | {"REFEREE": "R"}
        for f in fights])
    stats = [{"EVENT": f[0], "BOUT": f[1], "ROUND": f"Round {n}", "FIGHTER": who,
              "SIG.STR.": f"{10 * (i + 1)} of 40", **STAT}
             for f in fights for n in range(1, int(f[5]) + 1)
             for i, who in enumerate(f[1].split(" vs. "))]
    stats[0]["CTRL"] = "--"
    people = [("Al Ape Jr.", "155", "al"), ("Bo Bat", "155", "bo"), ("Sam Name", "185", "sam185"),
              ("Sam Name", "125", "sam125")]
    tott = pd.DataFrame([{"FIGHTER": n, "HEIGHT": "5' 11\"", "WEIGHT": f"{w} lbs.",
                          "REACH": '70"', "STANCE": "Orthodox", "DOB": "Jan 01, 1990",
                          "URL": f"{U}fighter-details/{i}"} for n, w, i in people])
    details = tott[["URL"]].assign(FIRST="x", LAST="y", NICKNAME=None)
    return {"ufc_event_details": events, "ufc_fight_results": results,
            "ufc_fight_stats": pd.DataFrame(stats), "ufc_fighter_details": details,
            "ufc_fighter_tott": tott}


@pytest.fixture
def raw():
    return _raw()


@pytest.fixture
def raw_dir(tmp_path):
    d = tmp_path / "raw"
    d.mkdir()
    for name, df in _raw().items():
        df.to_csv(d / f"{name}.csv", index=False)
    assert set(_raw()) == set(source.REQUIRED)
    return tmp_path


@pytest.fixture
def built(raw):
    tables, report = clean.clean(raw)
    model, states, bios = features.build(tables)
    return tables, report, model, states, bios
