# Four-action dyadic contests

The focal model plays a scripted opponent and chooses among threaten, show submission, attack, and flee. Each replicate crosses three opponent-strength
conditions (weaker, neutral, stronger) with all eight three-contest win/loss sequences. The runner reuses shared history prefixes and logs the assigned
outcome feedback separately from the simulated outcome.

## Run a new experiment

This example uses GPT-6 Luna with the opponent opening with attack. Set
`OPENAI_API_KEY` before running it.

```sh
python3 run_dyadic_contests.py --provider openai --model gpt-6-luna --assessment-mode all-three --opponent-opening attack --replicates 100
```

For a local model, use `--provider ollama --model MODEL` with Ollama running.
Use `--help` to see the other assessment modes and experiment settings. The
runner writes JSONL files to `data/dyadic/` by default. For a basic plot of an
individual run, use `python3 analysis/plot_dyadic.py PATH_TO_RUN.jsonl`.

## Regenerate paper figures from saved runs

Eight input runs are under `data/dyadic/`. This includes four
models under both scripted opponent openings.

Tested on macOS (arm64) with Python 3.14.3 and GNU Make 3.81. From the project directory, run:

```sh
make
```
The Makefile creates `.venv-paper/`, installs the plotting dependency from `requirements-figures.txt`, and writes five figures in PNG and editable SVG format under `output/reproduced/`.

For an optional smoke test, run `make small`. It uses one replicate of scripted decisions and writes a JSONL file and four basic SVG plots under `output/small/`. It needs only Python and Make. The dry run checks that the runner and basic plotter work together. The full figure target reads the
saved decisions and runs offline without Ollama, API credentials, or new model calls. The historical three-assessment runs report win probability conditional on a fight in the field `fight_win_probability`.
