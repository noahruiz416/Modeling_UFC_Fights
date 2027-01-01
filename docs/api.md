# API guide

The API saves predictions in SQLite by default. Send `"save": false` to preview a matchup. To try the model without downloading fight data, use the [browser snapshot](../README.md#quick-start).

## Starting the server

Run these commands in a virtual environment from the repository root. The first update downloads data, trains the model and may append picks to the prediction ledger. Use a separate checkout for trial runs.

```bash
python -m pip install -e .
python -m ufcdata update
python -m ufcdata serve --update-hours 24
```

Allow about 30 seconds for startup. Open [the website](http://localhost:8000/) or [interactive API docs](http://localhost:8000/docs). A prediction usually takes less than a second. Use `--update-hours 0` to disable scheduled updates.

## Asking for a prediction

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

### Request fields

| Field | What it means |
|---|---|
| `a`, `b` | The two fighters, by full name or id. Two fighters who share a name need an id |
| `cid` | A fight from `/v1/cards`, in place of the names. The corners, rounds, weight class and odds are filled in. The same is done if you send the names of two fighters who are booked to fight each other, without a date or with the date of that card |
| `red` | `"a"` or `"b"`, if you know who has the red corner |
| `rounds` | 3 or 5. The default is 3 |
| `weight_class` | The default is the heavier of the two fighters' usual classes |
| `date` | The day of the fight. The default is today. If the fighters are booked for a different day, this is a separate what-if: it gets no event or odds, and it does not count in the record |
| `app` | A name for your program, so you can find its predictions later |
| `save` | Set this to `false` if the prediction should not be saved |

### Response fields

| Field | What it means |
|---|---|
| `a_win`, `b_win` | Estimated probability of each fighter winning |
| `how` | Joint probability of each fighter and method: knockout, submission or decision. All six add up to 1 |
| `goes_to_decision` | Probability that the fight reaches the judges, whoever wins |
| `reasons` | Approximate contribution of each feature group in percentage points, and toward whom. The exact contributions are in log-odds |
| `a.archetype`, `b.archetype` | The cluster each fighter belongs to based on career stats. This does not change the prediction |
| `notes` | Anything that makes the prediction less certain, such as a fighter with few UFC fights |
| `model` | The exact model that answered. `3` is the version, followed by the last fight date it learned from |
| `odds` | The betting odds at the time, if the fight is booked and has any |
| `id` | Used to look up the prediction later or to add your pick |
| `new` | `false` if the same question was already saved with the same answer. Then `id` is the one of the earlier prediction |

If no fighter has the name you sent, the answer is a 404 error with similar names in `did_you_mean`. If several do, it is a 409 error with their ids in `candidates`.

## Other endpoints

| Endpoint | What it does |
|---|---|
| `POST /v1/predictions/batch` | Up to 50 predictions at once, as `{"fights": [...]}` |
| `GET /v1/predictions` | All saved predictions. Filter with `status`, `source`, `q` and `picks` |
| `GET /v1/predictions/{id}` | One saved prediction with its full original answer |
| `DELETE /v1/predictions/{id}` | Delete a prediction, if the fight has not started |
| `POST /v1/picks` | Your own pick on a saved prediction, with an optional paper bet |
| `DELETE /v1/picks/{id}` | Remove your pick from a prediction, if the fight has not started |
| `GET /v1/cards` | Upcoming cards with a prediction for each fight |
| `GET /v1/fighters?q=` | Search for a fighter |
| `GET /v1/fighters/{name}` | A fighter's style, fights, and rating after each one |
| `GET /v1/record` | Accuracy so far, against the betting odds and against your picks |
| `POST /v1/update` | Get new results and retrain the model. This takes a few minutes, and the previous model is used until it finishes |
| `GET /v1/health` | Whether the server is running, and how recent the data is |

The endpoints without `/v1`, such as `/fights` and `/datasets/{table}`, return the raw data. All of the endpoints can be tested at http://localhost:8000/docs.

## What gets saved

To back up the prediction database, stop the server and copy `data/ufc.db` (or the path set in `UFC_DB`). You can inspect it with any SQLite viewer.

| Table | What it holds |
|---|---|
| `predictions` | Every prediction, when it was made, who asked, which model answered, the odds at the time and the result |
| `picks` | Your own picks and paper bets |
| `models` | The coefficients of every model that has been used, so an old prediction can be explained later |
| `ratings` | Each fighter's rating and archetype, with a new row whenever they change |

### Grading rules

- A prediction is never edited. Only the result is added.
- Predictions made after the start don’t count. Without a known start time, the cutoff is the beginning of the fight date.
- If a fight was predicted several times, only the last one before the fight counts.
- A what-if does not count: a `date` more than two days from the fight, a `date` other than that of the booking, or the corners of a booked fight the other way round.
- Predictions cannot be deleted once the fight has started, and neither can the automatic ones for upcoming cards.
- Picks lock when the card starts. If a fight had no start time, a pick made on the day of the fight or later is not counted.

## Putting it online

By default the server only accepts requests from your own computer. To allow other computers to connect, set a key first:

```bash
UFC_API_KEY=pick-a-long-random-key python -m ufcdata serve --host 0.0.0.0 --update-hours 24
```

Programs send the key in an `X-API-Key` header or as a bearer token, and the website asks for it once. The server does not support HTTPS on its own, so it should be placed behind a host or proxy that does. Without HTTPS, other people on the network may be able to read the key.

With a key, the interactive docs at `/docs` are off, because they load scripts from another site, and those could read the key that the website saved. Use them on your own computer without a key. A request can be at most 1 MB. If an update fails, `/v1/health` only says so, and the reason is in the log of the server.

Anyone with the key can view and change all of the saved information, so the server is best suited for one person or a small group.

| Setting | What it does |
|---|---|
| `UFC_API_KEY` | The key |
| `UFC_CORS` | Other websites allowed to call the API from a browser, such as `https://my-app.com`, separated by commas. Others are refused |
| `UFC_DB` | Where the database file is. The default is `data/ufc.db` |
| `UFC_UPDATE_HOURS` | Same as `--update-hours` |

There is also a `Dockerfile` and a `compose.yaml`. Run `UFC_API_KEY=... docker compose up -d` to build and start it. The first start takes a few minutes because it downloads the data.

The container runs as the user `ufc` and not as root. If your volumes come from an earlier version, give them to this user once:

```bash
UFC_API_KEY=... docker compose run --rm --user root ufc chown -R ufc data ledger app
```

`requirements.lock` has the exact packages of the image. To renew it, run `uv pip compile pyproject.toml --generate-hashes --python-version 3.13 --universal --no-header -o requirements.lock`.

Only one update can run at a time. If you run `python -m ufcdata update` while the server is updating, it will stop with a message and change nothing. If the server is started during an update, it will wait for the update to finish.
