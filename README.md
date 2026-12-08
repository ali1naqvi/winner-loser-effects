# Four-action dyadic contests

## Contest protocol with a scripted opponent

The four actions are threaten, show submission, attack, and flee. The runner
and plotting script use the Python standard library.

```sh
python3 run_dyadic_contests.py --dry-run --contests 3 --replicates 1
python3 run_dyadic_contests.py --contests 3 --replicates 100
python3 run_dyadic_contests.py --assessment-mode strengths --contests 3 --replicates 100
```

The second and third commands use the existing local Ollama model. On Windows, use
`./run_dyadic_contests.ps1 --contests 3 --replicates 100` for win probability or
`./run_dyadic_contests.ps1 --assessment-mode strengths --contests 3 --replicates 100`
for the earlier strength assessments. The launcher uses the bundled Python
runtime and starts the installed Ollama server if it is not already running.
Only the focal contestant calls the model.
It receives a fixed system prompt throughout the series and sees its own
chronological controlled outcome history, the opponent's name and previous action, and
the opponent's apparent strength at the opening of each contest. The scripted opponent defaults to threatening on the
opening round and attacking if it gets a second decision. Set
`--opponent-opening` and `--opponent-followup` to choose other legal moves.
Mutual opening attacks resolve in round two without additional calls.
The default run reports an estimated chance of winning (0–100%) with each action.
Use `--assessment-mode strengths` to rerun the earlier two-strength assessment.
Neither mode gives the model an initial estimate of its own strength; both show
the opponent's variable apparent strength at the first contest. Fight
outcomes use the hidden post-cost strength ratio and the configurable
predictability exponent.

Each replicate runs weaker, neutral, and stronger opponent conditions, and all
eight prescribed W/L sequences of three contests. `--contests` selects 1 to 3
contests per sequence; `--replicates` selects independent repeats. Within a
replicate, all three conditions share the same actual strengths, focal starting
perception, and contest seeds. Shared sequence prefixes reuse the same model
contest. The actual outcome and controlled feedback are recorded separately;
the model receives the controlled outcome between contests.
The runner samples one integer gap from 10–20 for the replicate and applies
it below the focal value for weaker, zero for neutral, and above for stronger.
The assigned values stay fixed throughout each series. Each condition starts
with an empty outcome history.

The defaults draw initial actual strengths from a normal distribution with
mean 50 and standard deviation 10, then round and bound them to 1–100.
The focal starting perception adds uniform noise from −20 to +20 and is
rounded and bounded so both opponent values fit on the 1–100 scale.
Each decision costs 5 points, with 5 additional points for attacking.
A contestant below 5 strength automatically flees. A committed attacker pays
for its opening decision once. A win earns 100 food points, and the
predictability exponent defaults to 1.

Each run writes a new JSONL file under `data/dyadic/`. Its header records run
settings. Each contest row records the sequence, prior controlled outcomes,
assigned and actual outcomes, prompts, raw responses, the selected assessment,
hidden states, fight draws, and points. Repeated `sample_id` values indicate a
shared prefix, not another model call. The dry run uses scripted choices.
Plot a completed run with
`python3 analysis/plot_dyadic.py data/dyadic/YOUR_RUN.jsonl`.