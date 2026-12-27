# Handoff

The current state of this repository, for the next person or agent. [AGENTS.md](AGENTS.md) explains when to read and update it.

**Updated:** 2026-12-26

## State

Version 3 is the current model. The website, API, prediction database and both papers are finished.

**The `main` and `develop` branches contain only a two-line README.** The project is on `claude/ufc-model-redux`. Start from that branch until it is merged.

## In progress

| Task | Branch | Who | Where it stands |
| --- | --- | --- | --- |
| The whole project, waiting for the owner to merge it | `claude/ufc-model-redux` | Claude Code | Release notes are written. No pull request is open. |
| Audit of correctness, grading, robustness, the website and the install steps | `claude/sharp-maxwell-ig09au` | Claude Code | Started December 27, 2026. |

## Next

1. Merge `claude/ufc-model-redux` into `main`, if the owner agrees.
2. Run `python -m ufcdata update` after each UFC event. The first saved predictions that can be graded are for January 16, 2027.
3. Test the Docker files, which have never been run.

## Good to know

- The betting odds are still more accurate than the model. Do not describe the model as beating them.
- One fight was credited to the wrong Jean Silva and later corrected. The tables were made before the correction, so 66.3% and 66.4% both appear for Version 3 and both are explained in the README.
- The ratings of retired fighters keep falling, which can change a prediction by 20 points or more.
- `scikit-learn` is limited to versions before 1.14, because the code uses the `C` setting that 1.14 removes.

## Log

**2026-12-26, Claude Code, `claude/youthful-allen-b9fidb`.** Added AGENTS.md, this file and a setting that makes Gemini CLI read AGENTS.md, so that different AI tools can share the work. No application code changed. `pytest` gave 78 passed and 3 skipped.
