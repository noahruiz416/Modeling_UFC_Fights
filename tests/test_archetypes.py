import numpy as np

from ufcdata.modeling import archetypes as a


def career(**kw):
    """Ten average fights with some totals changed."""
    g = a.Groups.load()
    t = g.average * 10
    for k, v in kw.items():
        t[a.TOTALS.index(k)] = v
    return t


def test_names_match_what_the_groups_do():
    g = a.Groups.load()
    top = lambda rate: a.NAMES[g.centers[:, a.RATES.index(rate)].argmax()]
    assert top("takedowns") == top("control time") == "Mauler"
    assert top("submission wins") == "Submission hunter"
    assert top("knockdowns") == "Knockout artist"
    assert top("leg kicks") == "Technical kicker"
    k = {n: g.centers[i] for i, n in enumerate(a.NAMES)}
    ko = a.RATES.index("knockout wins")
    assert k["Brawler"][ko] > .5 > 0 > k["Point fighter"][ko]


def test_a_wrestler_is_a_mauler():
    t = career(td_landed=40, ctrl_seconds=5000, ko=1, sub=1, dec=7)
    assert a.NAMES[a.Groups.load().nearest(t)[0]] == "Mauler"


def test_shares_add_up():
    g = a.Groups.load()
    rows = np.tile(g.average, (6, 1))
    s = a.shares(g, rows, np.random.default_rng(0), 50)
    assert np.isclose(s.sum(), 1) and s.max() == 1  # identical fights cannot change the group
