# Strategic_Wordle_Hosts
Problem. The original Wordle is a popular game where players get 6 chances to guess a 5 letter word. This can also be modeled as a two-player zero-sum game where the host picks a secret word and the guesser tries to find the word in the fewest possible guesses. There are two versions of the host choosing a word that have already been studied. The first one is where the host picks a word uniformly at random, from the 2 315-word answer list, and in this situation, the optimal guesser needs 3.421 guesses on average [1, 2]. The second option for the host is to cheat and switch the word during the ongoing game while staying consistent with the hints the guesser has already uncovered. This version of the game is known as Absurdle [3] and it can always force the guesser to need 5 tries to get the word, and no strategy can solve every word in 4 tries [2]. Combining these two ideas, the proposed study is to analyze a distribution p such that an honest host commits to a probability distribution p over the words before the game begins, but these words are specifically chosen to make an optimal guesser need 5 guesses to solve the puzzle. First we will compute the equilibrium host distribution p* and its value V* , the expected number of guesses given an optimal guesser, and then we’ll ask LLMs to to act as hosts and measure how close they come to V*.

## Code

```
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python -m pytest -q tests
.venv/bin/python scripts/run_double_oracle.py --n 50 --seed 0 --out results/main/n50_s0.json
.venv/bin/python scripts/summarize.py results/main                       # table + summary.csv
```

- `wordle/feedback.py`: Wordle feedback (duplicate letters handled), vectorised pattern matrix `P[guess, answer]`.
- `wordle/solver.py`: `Game` (word subset + guess list) and `best_response(game, p)`, an exact p-weighted DP with branch and bound. Returns the tree and its cost vector `c(T, w)` for every word.
- `wordle/oracle.py`: `double_oracle(game)`. Restricted LP over generated trees (and, by default, a growing host word set) gives host `p` and guesser mix `q`; the best-response tree to `p` gives lower bound L and the hardest word against `q` gives upper bound U, so `L <= V* <= U` at every iteration.
- Defaults: guesser may use all 12,972 allowed words (`--guesses answers` for fast debugging); no 6-guess cap (runs report max tree depth and warn if it exceeds 6).
- `data/`: official answer list (2,315) and allowed guesses (12,972).

## Reproducing the final report

Everything below runs from the repo root after the setup above. All results the report cites are committed under `results/` (the folder is in `.gitignore`, so new runs must be added with `git add -f`).

### 1. Equilibrium on random lists (Table 1)

```
for n in 25 50 75 100; do for s in 0 1 2; do
  .venv/bin/python scripts/run_double_oracle.py --n $n --seed $s --quiet --out results/main/n${n}_s${s}.json
done; done
.venv/bin/python scripts/summarize.py results/main
```

n = 100 takes 20 to 60 minutes per seed. The host-oracle timing comparison (`results/timing/`) reruns the same lists with and without `--no-host-oracle`.

### 2. Look-alike family lists (Table 2)

```
bash scripts/run_cluster_experiments.sh          # all four families: ight ound atch ower
```

Results go to `results/cluster/` and the summary to `results/cluster/cluster_summary.csv`.

### 3. Re-scoring the LLM hosts from the logged replies (no API key needed)

Every LLM reply is logged in `results/llm/raw/` (50-word lists) and `results/llm_listsize/raw/` (list size), so the scores in Tables 3 and 4 can be recomputed with the exact best-response guesser without calling any model:

```
.venv/bin/python scripts/score_llm_hosts.py                                                    # Table 3
.venv/bin/python scripts/score_llm_hosts.py --config configs/llm_hosts_listsize.json --out results/llm_listsize
.venv/bin/python scripts/list_size_report.py                                                   # Table 4 and the gain figure
```

### 4. Rerunning the LLM hosts (needs an OpenRouter key and costs money)

```
export OPENROUTER_API_KEY=sk-or-...
.venv/bin/python scripts/run_llm_hosts.py check                    # validates model ids and the key, free
.venv/bin/python scripts/run_llm_hosts.py run                      # 50-word lists, about $11
.venv/bin/python scripts/run_llm_hosts.py run --config configs/llm_hosts_listsize.json --out results/llm_listsize   # list size, about $2.50
```

Add `--fake` to either `run` command for a free offline dry run. Runs are resumable and capped by the budgets in the config files. LLM replies are sampled at temperature 1.0, so a rerun gives new replies and slightly different scores.

### Files added for the LLM experiments

- `wordle/llm_host.py`: prompts, OpenRouter client, reply parsing.
- `scripts/run_llm_hosts.py`, `scripts/score_llm_hosts.py`: run and score LLM hosts; settings in `configs/llm_hosts.json` and `configs/llm_hosts_listsize.json`.
- `scripts/make_cluster_list.py`, `scripts/run_cluster_experiments.sh`, `scripts/cluster_report.py`: family-list experiment.
- `scripts/list_size_report.py`: list-size summary and figures.
