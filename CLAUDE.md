# delta0

The follow-up to [LC-ACT](https://github.com/gouthamk16/lc-act): a small VLM-backed policy, in the style of pi0.5, evaluated on SO-101 Bench (Isaac Lab). The README has the goal and the current next step.

## Environment

- Windows-native project. Isaac Lab runs on Windows here, not under WSL. Give PowerShell commands.
- One RTX 4060 Laptop GPU with 8 GB VRAM, shared by the simulator and the policy. Check VRAM before you launch a run. The user shares the GPU: when they say "stop all runs", stop everything at once.
- Python 3.11, the version Isaac Sim 5 needs.
- `research/` holds the user's study notes (pi0 FAST tokenizer, pi0.5 walkthrough). Don't restyle, lint or rewrite them.

## Coding style

The code follows [openpi](https://github.com/Physical-Intelligence/openpi), as LC-ACT does after its openpi-style refactor. When in doubt, match `lc_act/` in LC-ACT.

**Layout**
- One package, `delta0/`, split by role: `models/` (networks and their configs), `training/` (config, data loader, checkpoints, train loop), `sim/` (env wrapper, closed-loop policy, eval, bench), `shared/` (code that both sides use, such as normalization).
- Tests sit next to their module as `<module>_test.py`, run with pytest.
- Entry points run as modules: `python -m delta0.training.train`.

**Imports**
- One import per line, sorted by ruff's isort settings in `pyproject.toml`.
- Import internal modules, not names, under an underscore alias: `from delta0.models import vision as _vision`, then `_vision.FEATURE_DIM`.
- Import stdlib modules whole: `import dataclasses`, `import pathlib`. Names only from `typing` and `collections.abc`.

**Configs**
- Frozen dataclasses, `@dataclasses.dataclass(frozen=True)`, parsed into CLI flags with `tyro`. The field name is the flag name. Don't rename a flag once docs or run configs use it.
- Each field has a short trailing comment for its unit or meaning: `lr: float = 1.2e-3  # AdamW peak`.
- Group a long config with `#####` banner comments (Run, Length, Data, Optimization), as in LC-ACT's `TrainConfig`.
- A model config builds its model with `create()`.

**Modules and functions**
- Every module starts with a one-line docstring that says what it is.
- Constants are UPPER_CASE at the top, each with a trailing comment for its meaning: `HORIZON = 16  # actions per chunk`.
- Type hints everywhere, modern syntax (`list[str]`, `X | None`). Use a `Protocol` for an injected part, such as a vision encoder.
- Boolean flags are keyword-only (`*, with_scale: bool = False`). ruff's FBT rules enforce it.
- `zip(..., strict=True)`.
- Function bodies are short blocks of related lines with a blank line between blocks.
- Private helpers start with `_`. Module-level private helpers go at the bottom of the file.
- Use `print` for result lines that scripts grep. Use no logging framework.

**Docstrings and comments**
- A docstring is one line that states the tensor shapes in and out: `"""Images (b, t, h, w, 3) and state (b, t, 8) -> actions (b, horizon, 7)."""`. Add a second paragraph only for behaviour that isn't obvious.
- Inline shape notes are short and lowercase: ``# `feats` is (b * t, grid, c)``.
- Comments say why, never what: `# Built in this order so seeded runs draw the same initial weights.`

**Tests**
- Plain functions with plain `assert`, no test classes. The name states the behaviour: `test_std_is_clamped_away_from_zero`.
- Test observable behaviour: shapes, round trips, invariants, and the data never crossing a split or an episode boundary.

**Lint**
- `ruff check` and `ruff format` must be clean. `pyproject.toml` has openpi's rule set (line length 120, py311).

## Research rules carried over from LC-ACT

- Closed-loop success decides. In LC-ACT, val loss was anti-correlated with success, so a change stays only if it wins on the bench.
- Seed noise was about ±1.5 points in LC-ACT. Compare changes on paired episodes (same seeds and layouts), and confirm a winner on the full eval.
- Record each result and each rejected option in `docs/design.md`.

## Workflow

- Keep `docs/design.md` current, as LC-ACT does. Start it with the `ste-design-doc` skill when the first component lands. After that, every commit that adds or changes a feature, design or interface updates it in the same commit. Write it in ASD-STE100. Its section 10 lists the steps.
- Commit by explicit file list, never `git add -A` or `git commit -a`.
- Work on branches in this one checkout. Never create git worktrees for this repo.
- Keep the README lean: what the project is, the goal, what we expect to have, and the current next step. Update the next step when it changes.
