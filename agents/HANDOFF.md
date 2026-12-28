# Handoff

The current state of this repository, for the next person or agent. [AGENTS.md](../AGENTS.md) explains when to read and update it.

**Updated:** 2026-12-28

## State

Version 3, the website, API, prediction database and both papers are on `main`.

## In progress

| Task | Branch | Who | Where it stands |
| --- | --- | --- | --- |
| None | | | |

## Next

1. Review the code, ESPN data, odds and papers separately before licensing. Enable a private reporting channel.
2. Run `python -m ufcdata update` after each UFC event. The first saved predictions that can be graded are for January 16, 2027.
3. Before January 16, 2027 at 22:00 UTC (5 PM Eastern), run `python -m ufcdata update` from the root of the repository, then commit and push `ledger/`, `app/` and `data/espn`. The time of the push is what shows others that the predictions came first. On a copy, the update on December 27 added a line for all 63 upcoming fights, since combining the two Duclos records changed each prediction by up to 0.12 percentage points. No predicted winner changed.
4. After the card, wait until the UFC data has the results, which can take a day or two, then run the update and commit the same folders. If it is run earlier, a fight without a winner at ESPN will wait for the next update.

## Good to know

- The betting odds are still more accurate than the model. Do not describe the model as beating them.
- One fight was credited to the wrong Jean Silva and later corrected. The tables were made before the correction, so 66.3% and 66.4% both appear for Version 3 and both are explained in the README.
- The number of fights with odds depends on the run. It is 1,788 in the README, the model card and the first paper, 1,789 after the Jean Silva correction and 1,790 after the Duclos correction. The model picked 66.9%, 67.0% and 66.9% of winners, and the odds picked 69.6% each time.
- A winner in `ledger/results.csv` is kept as it was first saved, even if the result is overturned later. The database takes its results from the UFC data, so the two records can differ for such a fight.
- Fighters who have been away for around three years are rated on their form 180 days after their last fight, unless they are booked. This was added in commit 632961c.
- An update prints a message when an ESPN athlete moves to another fighter id. This usually means that the source used a second spelling, which belongs in `ALIASES` in `ufcdata/clean.py`.
- The tables in the README and the model card were made before the Jean Silva correction. To reproduce them, remove the age rule in `_Resolver` and the Duclos line in `ALIASES`, both in `ufcdata/clean.py`, restore `data/espn/athletes.csv` from `claude/ufc-model-redux` and run the experiments.
- `scikit-learn` is limited to versions before 1.14, because the code uses the `C` setting that 1.14 removes.

## Log

**2026-12-28, Codex, `docs/branch-workflow`.** Documented fork contributions, review and cleanup after merge. Checked documentation links and staged files.

**2026-12-28, Codex, `codex/refactor`.** Moved prediction and pick scoring out of the API route. The local suite passed with three skips for missing data.

**2026-12-28, Codex, `codex/organize-docs`.** Moved the contributor guide and security policy into `.github/` to keep the root clear. Checked links and staged files.

**2026-12-28, Codex, `codex/agent-map`.** Grouped the handoff, writing guide and coding map in `agents/` so each task can start with the relevant files. Checked local links and staged files.

**2026-12-28, Codex, `codex/open-source-readiness`.** Added an optional commit hook, automated checks for ignored files and credentials and guidance on generated files. The temporary index tests and workflow lint passed. This change did not run live data collection.

**2026-12-28, Codex, `codex/open-source-readiness`.** Added contributor checks, reporting instructions and a pull request form. CI now runs the tests and checks the ledger. The local test run passed 96 tests and skipped 3 with 318 warnings. The ledger did not change. The data update and hosted workflow were not run.

**2026-12-27, Claude Code, `claude/sharp-maxwell-ig09au`.** Reviewed the audit below. A prediction could still be added after a card had started if ESPN listed a wrong time, moved the start later on the same day or the clock of the computer was slow, so each of these now closes the ledger or stops the update. The messages for a refused download now say how to continue. The full test suite gave 96 passed and 3 skipped, and all 99 passed on a copy with the data. The January 16 card was graded again on a copy with other made-up results: a no contest, a draw, a disqualification, two overturned results, two cancelled fights, a late replacement, swapped corners and a fight moved to February. Changing every result from a given day on did not move any input of the fights up to that day, for five days between 2018 and 2024. The published table of experiments reproduced. Nothing was tested on Windows or macOS. The ledger and the model were not updated in this repository.

**2026-12-27, Claude Code, `claude/sharp-maxwell-ig09au`.** Audited the grading, the inputs, the downloads, the API, the website and the install steps, then fixed what is listed under the reliability update in the release notes. The full test suite gave 89 passed and 3 skipped, and the 3 skipped tests passed on a copy with the data. The January 16 card was graded on a copy with made-up results, where the ledger and the database both counted the 12 fights that had a winner. The tables in the README and the model card reproduced, along with the tables of the three versions and of what improved Version 3 in the model comparison. The CatBoost table there and the two papers were not run again. For 527 fights, deleting every later fight did not change any input. The Docker image and compose file ran in a sandbox with host networking, including an update and a restart, so the port mapping in `compose.yaml` was not tested. The ledger and the model were not updated in this repository.

After this, the writing style guide was added, and a few lists in the papers, the model comparison and this file were reworded to follow it. No number, claim or limitation changed.

**2026-12-26, Claude Code, `claude/youthful-allen-b9fidb`.** Added AGENTS.md, this file and a setting that makes Gemini CLI read AGENTS.md, so that different AI tools can share the work. No application code changed. `pytest` gave 78 passed and 3 skipped.
