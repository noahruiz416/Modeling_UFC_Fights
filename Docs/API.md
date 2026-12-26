# API Guide

## Summary
This runs the model as a small server with its own website and database. Any program that can call a web address can ask it for a prediction, and every prediction is saved so it can be graded after the fight.

## Starting It
```bash
pip install -e .
python -m ufcdata update                     #first time only, gets the data
python -m ufcdata serve --update-hours 24    #website at http://localhost:8000, checks for new results daily
```
It takes around 30 seconds to start. After that a prediction takes well under a second.

## Asking for a Prediction
```bash
curl localhost:8000/v1/predictions -H 'Content-Type: application/json' \
  -d '{"a": "Khabib Nurmagomedov", "b": "Alex Pereira", "app": "my-app"}'
```
```python
import requests

r = requests.post("http://localhost:8000/v1/predictions",
                  json={"a": "Steve Garcia", "b": "Yair Rodriguez", "red": "b", "rounds": 5, "app": "my-app"}).json()
print(r["a_win"], r["how"]["a"]["KO/TKO"], r["reasons"][0])
```
```javascript
const r = await fetch('http://localhost:8000/v1/predictions', {
  method: 'POST', headers: {'Content-Type': 'application/json'},
  body: JSON.stringify({a: 'Steve Garcia', b: 'Yair Rodriguez', app: 'my-app'})
}).then(r => r.json());
```

What you can send:

| Field | What it means |
|---|---|
| `a`, `b` | The two fighters, by full name or id. Two fighters who share a name need an id |
| `cid` | A fight from `/v1/cards`, in place of the names. The corners, rounds, weight class and odds are filled in |
| `red` | `"a"` or `"b"`, if you know who has the red corner |
| `rounds` | 3 or 5. The default is 3 |
| `weight_class` | The default is the heavier of the two fighters' usual classes |
| `date` | The day of the fight. The default is today |
| `app` | A name for your program, so you can find its predictions later |
| `save` | `false` to not keep it |

What comes back:

| Field | What it means |
|---|---|
| `a_win`, `b_win` | Chance of each fighter winning |
| `how` | Chance of each fighter winning by knockout, submission or decision. All six add up to 1 |
| `goes_to_decision` | Chance the fight reaches the judges, whoever wins |
| `reasons` | Roughly how many points each area moves the win chance, and toward whom |
| `a.archetype`, `b.archetype` | What kind of fighter each one is. This does not change the prediction |
| `notes` | Anything that makes the prediction less certain, such as a fighter with few UFC fights |
| `model` | The exact model that answered. `3` is the version, followed by the last fight date it learned from |
| `id` | Use this to look it up later or to add your pick |

## Everything Else

| Address | What it does |
|---|---|
| `POST /v1/predictions/batch` | Up to 50 predictions at once, as `{"fights": [...]}` |
| `GET /v1/predictions` | Everything saved. Filter with `status`, `source`, `q` and `picks` |
| `GET /v1/predictions/{id}` | One saved prediction with its full original answer |
| `DELETE /v1/predictions/{id}` | Remove one that has no result yet |
| `POST /v1/picks` | Your own pick on a saved prediction, with an optional paper bet |
| `GET /v1/cards` | Upcoming cards with a prediction for each fight |
| `GET /v1/fighters?q=` | Search for a fighter |
| `GET /v1/fighters/{name}` | A fighter's style, fights, and rating after each one |
| `GET /v1/record` | Accuracy so far, against the betting odds and against your picks |
| `POST /v1/update` | Get new results and retrain. It takes a few minutes and the old model keeps answering until it is done |
| `GET /v1/health` | Whether it is running, and how fresh the data is |

The addresses without `/v1`, such as `/fights` and `/datasets/{table}`, return the raw data. You can try all of them at http://localhost:8000/docs.

## What Gets Saved
Everything is in one SQLite file, `data/ufc.db`. You can open it with any SQLite viewer, and copying it is a full backup if the server is stopped.

| Table | What it holds |
|---|---|
| `predictions` | Every prediction, when it was made, who asked, which model answered, the odds at the time and the result |
| `picks` | Your own picks and paper bets |
| `models` | The weights of every model that has been used, so an old prediction can be explained later |
| `ratings` | Each fighter's rating and archetype, with a new row whenever they change |

A few rules keep the record honest:
 - A prediction is never edited. Only the result is added.
 - A prediction made after the fight is closed and not counted. If a fight had no start time, this includes the day of the fight.
 - If a fight was predicted several times, only the last one before the fight counts.
 - Predictions cannot be deleted once the fight has started, and neither can the automatic ones for upcoming cards.
 - Picks lock when the card starts. If a fight had no start time, a pick made on the day of the fight or later is not counted.

## Putting It Online
By default it only answers your own computer. To open it to others, set a key first:
```bash
UFC_API_KEY=pick-a-long-random-key python -m ufcdata serve --host 0.0.0.0 --update-hours 24
```
Programs send the key in an `X-API-Key` header, and the website asks for it once. The server does not do HTTPS on its own, so put it behind a host or proxy that does. Otherwise the key can be read on the way.

Anyone with the key can see and change everything, so this is made for one person or a small group.

| Setting | What it does |
|---|---|
| `UFC_API_KEY` | The key |
| `UFC_CORS` | Other websites allowed to call the API from a browser, such as `https://my-app.com`, separated by commas. Others are refused |
| `UFC_DB` | Where the database file is. The default is `data/ufc.db` |
| `UFC_UPDATE_HOURS` | Same as `--update-hours` |

There is also a `Dockerfile` and a `compose.yaml`. Run `UFC_API_KEY=... docker compose up -d` to build and start it. The first start downloads the data, so give it a few minutes.
