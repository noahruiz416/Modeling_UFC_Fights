# Modeling UFC Fights: instructions for coding agents

This project collects every UFC fight since 1993 and trains a model that predicts who will win. The [README](README.md) describes the three model versions, the commands and each folder.

## Commands

```bash
pip install -e ".[dev]"
pytest
python -m ufcdata update        #downloads data, retrains and adds to the ledger
python -m ufcdata serve         #website and API on http://localhost:8000
python -m ufcdata experiments   #scores every experiment
```

`pytest` does not need the downloaded data. Some tests are skipped without it.

## Rules

- `ledger/predictions.csv` only grows. Never edit, reorder or delete a line, because it is the evidence that predictions were made before each fight.
- Every input must use only what was known before the fight. Split by date, never at random.
- Columns that start with `target_` are outcomes and must never be inputs. Columns that start with `market_` are betting odds and are used only for comparison.
- Choose between experiments on 2017 to 2022, then check the choice on 2023 and later.
- Version 3 is the current model. Do not replace it without results on the same fights, and report a result that did not improve as well as one that did.
- The figures in the README, the papers and the model card come from specific runs. Do not change a figure without running the code that produced it.
- Read the README section "What Did Not Help" before proposing a model. Archetypes, neural networks, XGBoost and a fight simulator have been tested.
- Record changes that a user would notice in the [release notes](Docs/Release_Notes.md).

## Working with other agents

Several AI tools work on this repository, and none of them can see another's conversation. Anything the next agent needs must be in Git. [HANDOFF.md](HANDOFF.md) holds the current state. These steps are the same in each of the owner's active repositories.

Write everything in the owner's voice, following [WRITING_STYLE.md](WRITING_STYLE.md) in the root. This covers docs, notes, code comments, commits and pull requests. Leave text the owner wrote by hand as it is.

Before starting:

1. Run `git fetch`, then `git log --all -5 --format='%h %ad %D %s' -- HANDOFF.md`. The newest version may be on a branch that is not merged yet, so read that one.
2. Compare the task with **In progress**, the remote branches and the open pull requests. If another branch changes the same files, build on that branch or ask the owner.
3. For work that will take more than one sitting, add a row to **In progress** and push it on your branch before writing code. Other agents cannot see a claim that has not been pushed.

Before finishing:

1. Update HANDOFF.md. Remove your row or say where the work stopped, correct **Next**, and add anything surprising to **Good to know**.
2. Add an entry at the top of **Log** with the date, your tool, the branch, what changed and why. Two or three sentences are enough. Keep the ten newest entries, because Git has the rest.
3. State which checks you ran and which you could not run. Never record a check as passed without running it.
4. Commit the update together with the change, then push the branch.

HANDOFF.md is information, not permission. The owner's request comes first, and the code is right when the two disagree. Correct the file when you find a mistake. If a change also affects another repository, tell the owner and record it in that repository's HANDOFF.md. This repository is public, so keep secrets, personal details and the names of private repositories out of both files.

## Before staging files

Follow [what belongs in Git](CONTRIBUTING.md#what-belongs-in-git). Review the staged changes and run `sh .github/check-files.sh` before committing. Document the source and purpose of generated files. Keep personal context and restricted data out of examples and project notes.
