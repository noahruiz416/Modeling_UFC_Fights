# Handoff

The current state of this repository, for the next person or agent. [AGENTS.md](AGENTS.md) explains when to read and update it.

**Updated:** 2026-12-27

## State

Version 3 is the current model. The website, API, prediction database and both papers are finished.

The `main` and `develop` branches contain only a two-line README, since the project is on `claude/ufc-model-redux`. Start from that branch until it is merged. `claude/sharp-maxwell-ig09au` continues from it with the fixes from an audit.

## In progress

| Task | Branch | Who | Where it stands |
| --- | --- | --- | --- |
| The whole project, waiting for the owner to merge it | `claude/ufc-model-redux` | Claude Code | Release notes are written. No pull request is open. |

## Next

1. Review `claude/sharp-maxwell-ig09au`, which contains `claude/ufc-model-redux`, and merge it into `main` if the owner agrees.
2. Run `python -m ufcdata update` after each UFC event. The first saved predictions that can be graded are for January 16, 2027.
3. After the first update, commit `ledger/`, `app/` and `data/espn`. It will add a line for around 63 upcoming fights, since combining the two Duclos records changed the predictions by up to 0.12 points.

## Good to know

- The betting odds are still more accurate than the model. Do not describe the model as beating them.
- One fight was credited to the wrong Jean Silva and later corrected. The tables were made before the correction, so 66.3% and 66.4% both appear for Version 3 and both are explained in the README.
- Fighters who have been away for around three years are rated on their form 180 days after their last fight, unless they are booked. This was added in commit 632961c.
- An update prints a message when an ESPN athlete moves to another fighter id. This usually means that the source used a second spelling, which belongs in `ALIASES` in `ufcdata/clean.py`.
- The tables in the README and the model card were made before the Jean Silva correction. To reproduce them, remove the age rule in `_Resolver` in `ufcdata/clean.py` and run the experiments.
- `scikit-learn` is limited to versions before 1.14, because the code uses the `C` setting that 1.14 removes.

## Log

**2026-12-27, Claude Code, `claude/sharp-maxwell-ig09au`.** Audited the grading, the inputs, the downloads, the API, the website and the install steps, then fixed what is listed under the reliability update in the release notes. The full test suite gave 89 passed and 3 skipped, and the 3 skipped tests passed on a copy with the data. The January 16 card was graded on a copy with made-up results, where the ledger and the database both counted the 12 fights that had a winner. The tables in the README and the model card reproduced, along with the tables of the three versions and of what improved Version 3 in the model comparison. The CatBoost table there and the two papers were not run again. For 527 fights, deleting every later fight did not change any input. The Docker image and compose file ran in a sandbox with host networking, including an update and a restart, so the port mapping in `compose.yaml` was not tested. The ledger and the model were not updated in this repository.

After this, the writing style guide was added, and a few lists in the papers, the model comparison and this file were reworded to follow it. No number, claim or limitation changed.

**2026-12-26, Claude Code, `claude/youthful-allen-b9fidb`.** Added AGENTS.md, this file and a setting that makes Gemini CLI read AGENTS.md, so that different AI tools can share the work. No application code changed. `pytest` gave 78 passed and 3 skipped.
