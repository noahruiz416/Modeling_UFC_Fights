"""Do UFC fighters fall into archetypes, and do the archetypes match their reputations?

Writes group_counts.csv, profiles.csv, fighters.csv and reputations.csv next to this file. Takes under two minutes.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import HDBSCAN, KMeans
from sklearn.metrics import adjusted_rand_score

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parent.parent))
from ufcdata import store  # noqa: E402
from ufcdata.modeling import archetypes as a  # noqa: E402

# What each fighter is known for. Placements of the starred fighters had been seen before the claims were written
REPUTATIONS = {
    "Knockout artist": "Francis Ngannou, Derrick Lewis*, Anthony Johnson, Conor McGregor, Alex Pereira, Chuck Liddell, "
                       "Junior Dos Santos, Mark Hunt",
    "Mauler": "Khabib Nurmagomedov, Islam Makhachev, Georges St-Pierre, Cain Velasquez, Kamaru Usman, Daniel Cormier, "
              "Colby Covington, Merab Dvalishvili, Khamzat Chimaev, Curtis Blaydes",
    "Submission hunter": "Charles Oliveira*, Jim Miller*, Demian Maia*, Ronda Rousey, Brian Ortega, Nate Diaz*, "
                         "Paul Craig*, Fabricio Werdum",
    "Brawler": "Justin Gaethje, Max Holloway*, Dustin Poirier*, Robbie Lawler, Donald Cerrone*",
    "Point fighter": "Sean Strickland*, Belal Muhammad*, Dominick Cruz, Joanna Jedrzejczyk, Kelvin Gastelum*",
    "Technical kicker": "Lyoto Machida*, Leon Edwards, Stephen Thompson, Israel Adesanya, Jon Jones"}


def main():
    f = a.fights(pd.read_parquet(store.DATA_DIR / "processed" / "fighter_fights.parquet"))
    t, average, names = a.careers(f), f[a.TOTALS].mean().to_numpy(), f.groupby("fighter_id").fighter.last()
    g, totals, rng = a.Groups.load(), t.to_numpy(), np.random.default_rng(0)
    x, label = g.scale(totals), g.nearest(totals)
    rows = {k: v[a.TOTALS].to_numpy() for k, v in f.groupby("fighter_id") if k in t.index}
    print(len(t), "fighters")
    for size in (10, 20, 40):
        found = HDBSCAN(min_cluster_size=size).fit_predict(x)
        print("density-based clusters of at least", size, "fighters:", found.max() + 1)

    # The same fighter sorted twice, from alternate fights. Ten or more fights only
    long = [i for i, r in rows.items() if len(r) >= 10]
    halves = [np.array([rows[i][s::2].sum(0) for i in long]) for s in (0, 1)]
    out = []
    for k in range(3, 13):
        whole = a.Groups.fit(totals, average, k)
        base = whole.nearest(totals)
        again = []
        for s in range(20):
            pick = rng.integers(0, len(x), len(x))
            again.append(adjusted_rand_score(base, KMeans(k, n_init=5, random_state=s).fit(x[pick]).predict(x)))
        p, q = (whole.nearest(h) for h in halves)
        chance = (np.bincount(p, minlength=k) * np.bincount(q, minlength=k)).sum() / len(p) ** 2
        out.append((k, np.mean(again), (p == q).mean(), chance))
    counts = pd.DataFrame(out, columns=["groups", "stability", "halves_agree", "halves_by_chance"]).round(3)
    counts.to_csv(HERE / "group_counts.csv", index=False)
    print(len(long), "fighters with 10+ fights\n", counts.to_string())

    s = t.groupby(label).sum()
    minutes = s.duration_seconds / 60
    prof = pd.DataFrame({"fighters": np.bincount(label), "knockout_wins": s.ko / s.fights, "submission_wins": s["sub"] / s.fights,
                         "decision_wins": s.dec / s.fights, "minutes_per_fight": minutes / s.fights,
                         "takedowns_per_15": s.td_landed / minutes * 15, "control": s.ctrl_seconds / s.duration_seconds,
                         "strikes_thrown_per_min": s.sig_attempted / minutes, "knockdowns_per_15": s.kd / minutes * 15,
                         "leg_share": s.leg_attempted / s.sig_attempted, "body_share": s.body_attempted / s.sig_attempted})
    prof.insert(0, "archetype", a.NAMES)
    prof.round(3).to_csv(HERE / "profiles.csv", index=False)
    print(prof.round(2).to_string())

    share = np.array([a.shares(g, rows[i], rng, 500) for i in t.index])
    own = share[np.arange(len(t)), label]
    people = pd.DataFrame(share.round(3), columns=[n.lower().replace(" ", "_") for n in a.NAMES])
    people.insert(0, "fighter", names[t.index].to_numpy())
    people.insert(1, "fights", t.fights.to_numpy().astype(int))
    people.insert(2, "archetype", [a.NAMES[k] for k in label])
    people.sort_values(["archetype", "fighter"]).to_csv(HERE / "fighters.csv", index=False)
    print(f"land in own group: median {np.median(own):.2f}, 80%+ of the time {np.mean(own >= .8):.2f}, under half {np.mean(own < .5):.2f}")

    pct, claims = pd.DataFrame(x).rank(pct=True).to_numpy() * 100, []
    for kind, who in REPUTATIONS.items():
        for n in who.split(", "):
            i = max(np.where(names[t.index] == n.rstrip("*"))[0], key=lambda j: totals[j, 0])
            order = np.argsort(-share[i])
            claims.append((n.rstrip("*"), int(totals[i, 0]), kind, a.NAMES[label[i]], share[i][a.NAMES.index(kind)],
                           a.NAMES[order[0]], share[i][order[0]], a.NAMES[order[1]], share[i][order[1]], n.endswith("*")))
    c = pd.DataFrame(claims, columns=["fighter", "fights", "reputation", "placed", "share_in_reputation", "most_often",
                                      "share", "next", "next_share", "placement_seen_before"])
    c.to_csv(HERE / "reputations.csv", index=False)
    hit = c.reputation == c.placed
    print(c.to_string(), "\nmatched", hit.sum(), "of", len(c), "| not seen before", hit[~c.placement_seen_before].sum(), "of", (~c.placement_seen_before).sum())
    guess = sum((c.reputation[~c.placement_seen_before] == n).sum() * (label == k).mean() for k, n in enumerate(a.NAMES))
    print("expected by chance among unseen %.1f" % guess)


if __name__ == "__main__":
    main()
