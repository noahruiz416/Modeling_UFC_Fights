# Modeling UFC Fights: instructions for coding agents

Open the [coding map](agents/README.md) for source files and checks. Follow the [writing guide](agents/WRITING_STYLE.md) when writing. Preserve the owner’s wording.

This project collects every UFC fight since 1993 and trains a model that predicts who will win. The [README](README.md) describes the three model versions, the commands and each folder.

## Rules

- `ledger/predictions.csv` only grows. Never edit, reorder or delete a line, because it is the evidence that predictions were made before each fight.
- Every input must use only what was known before the fight. Split by date, never at random.
- Columns that start with `target_` are outcomes and must never be inputs. Columns that start with `market_` are betting odds and are used only for comparison.
- Choose between experiments on 2017 to 2022, then check the choice on 2023 and later.
- Version 3 is the current model. Do not replace it without results on the same fights, and report a result that did not improve as well as one that did.
- The figures in the README, the papers and the model card come from specific runs. Do not change a figure without running the code that produced it.
- Read the README section "What Did Not Help" before proposing a model. Archetypes, neural networks, XGBoost and a fight simulator have been tested.
- Record changes that a user would notice in the [release notes](Docs/Release_Notes.md).

## Coordination

Follow the [branch workflow](.github/CONTRIBUTING.md#branches-and-pull-requests). Fetch the canonical remote and start one short-lived branch from the latest `main` per task. Coordinate overlapping work before branching. Use a pull request and report checks. Do not push directly to `main`, rewrite shared history, merge or delete branches without explicit owner authorization.

Check open pull requests and compare branches with `git log --all -5 -- agents/HANDOFF.md HANDOFF.md`. Read the latest [handoff](agents/HANDOFF.md). For work across sessions, push a claim under In progress before starting.

Update the handoff with open work, next steps and any surprises. Prepend a dated Log entry with the tool, branch, reason and checks. Keep the ten newest entries. Record only checks you ran. Commit the update with the change and push the branch. Keep secrets and personal details out of notes. Follow the owner’s request and verify notes against the code.

## Before staging files

Follow [what belongs in Git](.github/CONTRIBUTING.md#what-belongs-in-git). Review the staged changes and run `sh .github/check-files.sh` before committing. Document the source and purpose of generated files. Keep personal context and restricted data out of examples and project notes.
