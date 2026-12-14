# The Impostor Game

In *The Impostor Game*, four players know a secret word and one does not. Each player gives one word per round for three rounds. The players then vote to identify the impostor, who can still win by guessing the secret word if caught.

This project investigates how five Large Language Models (LLMs) choose their clues, how much information these clues reveal and how players use them to identify the impostor. Across 450 simulated games, non-impostors tended to give more revealing clues in the first round, while some models showed a preference for specific positions in the voting list.

[Read the paper](The_Impostor_Game_Alessia_Tranquilli.pdf)

## Analysis

1. [Experiment overview](notebooks/01_experiment_overview.ipynb) summarises game outcomes and model performance.
2. [Clue selection and information disclosure](notebooks/02_rq1_word_choice.ipynb) examines how clues change across roles and rounds and how easily the secret word can be inferred.
3. [Voting behaviour](notebooks/03_rq2_voting.ipynb) compares voting decisions with linguistic evidence and examines the role of candidate order.

## Repository contents

- [data](data/) contains the secret words and human annotations.
- [prompts](prompts/) contains the instructions given to the players.
- [src](src/) contains the game engine, model clients and analysis functions.
- [experiments](experiments/) contains the scripts for preparing the data and running games.
- [results](results/experiment/) contains the run plan and all 450 game logs.

## Running the notebooks

The notebooks use the saved logs and require no API keys. With Python 3.12, install the following dependencies and download Open English WordNet.

```bash
python -m pip install numpy scipy matplotlib wn pydantic jupyterlab
python -c "import wn; wn.download('oewn:2025')"
```

Download `numberbatch-en-19.08.txt.gz` from [ConceptNet Numberbatch](https://github.com/commonsense/conceptnet-numberbatch#downloads) and place it in `data/processed/.embedding_cache/` without extracting it. Run `python -m jupyterlab` from the repository root.

---

Alessia Tranquilli · Natural Language Processing · Università degli Studi di Milano
