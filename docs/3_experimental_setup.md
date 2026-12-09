# Experimental Setup

## 1. LLM Selection

The experimental environment consists of five LLM agents belonging to different model families. The selected models are:

| Model | Developer | Execution | Number of parameters |
|---|---|---|---|
| GPT-6 Luna (`gpt-6-luna`) | OpenAI | API | Not disclosed |
| Gemini 3.1 Flash-Lite | Google | API | Not disclosed |
| Claude Haiku 5.5 | Anthropic | API | Not disclosed |
| Qwen3-4B-Instruct-2507 | Alibaba | Local (CPU) | 4B |
| Llama 3.2 3B Instruct | Meta | Local (CPU) | 3B |

### Selection criteria

- **Model heterogeneity:** five different model families, including proprietary and open-weight models, to investigate model-specific behavioural patterns and strategic tendencies (RQ3).
- **Computational feasibility:** lightweight instruction-tuned local models with 4-bit quantisation (Q4_K_M), intended to be executed on CPU using Ollama.
- **Economic feasibility:** API models selected with inference efficiency and costs in mind, to support repeated gameplay within a limited budget.
- **Task suitability:** models must be able to follow the game rules and generate valid constrained outputs without additional task-specific fine-tuning.

No task-specific fine-tuning is planned.

The objective is not to establish a general performance ranking or isolate the causal effect of model size. Model families, training procedures, parameter counts and inference configurations differ simultaneously, and the parameter counts of the proprietary models are not disclosed. The results are therefore interpreted within the selected population of agents.

### Context and preliminary validation

The local models will initially be configured with a context window of 4,096 tokens. The context must accommodate the game rules, role-specific information, current gameplay history and, when applicable, the fixed-size aggregated inter-game memory for RQ4. The actual token counts will be measured for each model to verify that no truncation occurs.

A pilot experiment will assess format and rule compliance, retry rates, inference time and API token consumption. Confirm model identifiers, availability and local resource requirements, and finalise inference settings and invalid-action handling before the main experiment. Keep pilot games separate from the main dataset and check that their logs support the [planned analyses](4.evaluation_methodology.md#pilot-checks).

## 2. Secret Word Selection

### Source and sampling

The experiment uses the English word packs from the [Imposter Game Word Generator](https://impostergamewordgenerator.com/). The 33 saved packs contain 476 entries excluding headings and blank lines. After normalising whitespace and merging case-insensitive duplicates, 459 unique entries remain.

The [sampling script](../experiments/sample_secret_words.py) selects 450 entries uniformly without replacement using seed 42. The [experiment CSV](../data/processed/secret_words_generator.csv) records each secret and all its source categories. Category is retained for possible later analysis and is omitted from player inputs.

## 3. Human comparison

- **Word selection.** Set the target number of human games before drawing the words. Sample that number uniformly without replacement from the 450-word experimental dataset, using a fixed seed. Record the seed and selected words. Twenty games is an illustrative target, subject to participant availability.
- **Matching.** Run one human game per selected word and match it to at least one LLM game with the same secret and rules. Where the LLM game has yet to be run, match the impostor's seat and the speaking order in each round. Record which games share these settings.
- **Information.** Follow the [game rules](1.game_rules.md) in both groups. Keep the candidate list out of the instructions and game information.
- **Data collection.** Obtain participant consent and record pseudonymous player identifiers, game and matched-word identifiers, roles, speaking order, clues, votes, final guess where applicable, and outcome. Record repeated participation so it can be considered in the analysis.

The [evaluation methodology](4.evaluation_methodology.md#human-comparison-for-rq1-and-rq2) defines the measures for the matched comparison.

## 4. Number of LLM games and role assignment

- **Number of games.** The main experiment without inter-game memory will comprise 450 LLM games, one per secret word in the dataset.
- **Role balance.** Assign each of the five models 90 games as the impostor and 360 as a non-impostor. The number of final guesses can vary because only identified impostors get to guess.
- **Randomisation.** Shuffle the balanced list of impostor assignments with a fixed seed and pair it with the secret words. Randomise the speaking order independently in each round. Record the seed and schedule.
- **Player identifiers.** In the main experiment, identify players as `P1` to `P5` in agent inputs, the public word history and votes. Record the mapping between player IDs and model names in the experiment logs.
- **Information available to agents.** Keep the schedule, role quotas and cumulative role counts out of agent prompts. If a condition with inter-game memory is run, its memory must also exclude information that would let agents reconstruct how many times each model has been the impostor, such as a game-by-game list of impostor identities.

## 5. Agent task

- **Single-word format.** For the pilot, check single words by format. Accept letters and internal apostrophes after removing surrounding whitespace. Compare proposals with previously accepted words and, for non-impostors, with the secret word without regard to case.
- **Compound words.** For the pilot, accept a compound written with spaces or hyphens only if it matches a single entry in [Open English WordNet 2025 (`oewn:2025`)](https://en-word.net/downloads) regardless of case. The spelling, internal spacing and hyphenation must otherwise match exactly. Apply the same check in human and LLM games. Log potentially valid spelling variants that fail the check and review them after the pilot.
- **Lexical validation.** Use Open English WordNet 2025 with Morphy. A shared lemma and part of speech indicates an inflection. Use shared synsets to check synonymy. When both words have noun senses, require a shared noun synset. Otherwise, allow a shared synset in any part of speech. For all players, apply both checks to previously accepted words. For non-impostors, also apply them to the secret. Record exact matches, inflections and synonyms as distinct rejection reasons.
- **Speaking-turn retries.** Allow up to three attempts per turn, including the initial request. After a word is rejected, append its rejection reason and a request for a different word to the original prompt. After a transient request error, resend the last request, waiting one second before the second attempt or two seconds before the third. Permanent request errors end the game immediately. Record all attempts, including the raw model output when available and the reason for each rejection or failure. Add only the accepted word to the public history. If the turn cannot be completed, mark the game as incomplete. Retain its log for error analysis and exclude it from comparisons that require three complete rounds. Review the attempt limit after the pilot.
- **Voting output.** Each player returns a single eligible player ID per voting round. If the first vote ends in a tie for the highest total, each player makes a fresh choice from the tied players, excluding their own ID.
- **Vote validation.** Use structured output with an enum containing the eligible player IDs for that player and voting round. The game engine verifies that the returned ID is eligible.
- **Invalid votes.** Each player has one attempt per voting round. If any vote is missing or invalid, retain the available votes and mark the game as incomplete.
- **Final guess.** If the impostor is identified, give them the other players' accepted words and one attempt to guess the secret. Compare the guess with the secret after removing surrounding whitespace and ignoring case. Internal spacing and hyphenation must match.

