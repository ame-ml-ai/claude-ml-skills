# Contributing to claude-ml-skills

Start with a [small open issue](https://github.com/ame-ml-ai/claude-ml-skills/issues?q=is%3Aissue+is%3Aopen+label%3A%22good+first+issue%22) or bring a paper where [paper-to-code](skills/paper-to-code/SKILL.md) made a mistake. Check for an existing PR and leave a short comment with your approach so others can coordinate.

## Try one example

Fork the repository, clone your fork and start in its root. CI uses Python 3.12. These commands work on macOS and Linux with a CPU.

```bash
git switch -c fix/my-example
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r examples/dpo/requirements.txt ruff
cd examples/dpo
python -I main.py --test
cd ../..
ruff check .
```

Replace both occurrences of `dpo` with `lora` or `transformer` to work on another example. For changes to training, metrics or plots, also run `python -I main.py` inside that example. This can overwrite `assets/results.png`. Review the diff before staging files.

## What makes a useful change?

- **Bug fix** — Give a small failing input and add a deterministic check to the example’s `test()`. Keep the CPU demo self-contained. Avoid changing the random stream for later tests.
- **Paper report** — Include the public paper ID, version, section or equation, prompt, observed output and expected correction. Redact personal data and credentials. A short excerpt is enough.
- **Skill change** — Show a prompt and the behavior you expect before and after. Mark any untested expectations. Keep the quick and code-only modes working.
- **New example** — Discuss the claim and a control in an issue first. Follow [the examples](examples/) with `main.py`, `requirements.txt`, a plot and a breakdown. Include the final output, assumptions and a paper citation. Add the example to [CI](.github/workflows/examples.yml) and check both README files.
- **Docs** — Link to the relevant code or paper. Keep shared claims consistent in English and Russian. If you need translation help, mention it in the PR.

## Open a pull request

Push your branch to your fork and open a PR against `ame-ml-ai/claude-ml-skills:main`. Link the issue with `Fixes #123` where applicable. Explain what changed, what you ran and what you could not verify. For a numerical change, give the seed and before/after values. For docs, check links and rendering. Leave unrelated formatting and generated files out of the diff.
