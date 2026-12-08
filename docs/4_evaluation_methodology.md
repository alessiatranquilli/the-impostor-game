# Evaluation Methodology

The initial analysis uses the [main experiment without inter-game memory](3.experimental_setup.md#4-number-of-llm-games-and-role-assignment).

- **RQ1 and RQ2** describe the overall patterns for each role by pooling observations across the five models.
- **RQ3** examines whether those patterns recur within individual models and compares the models within each role using the same measures and contrasts.

## RQ1 — Non-impostor behaviour

### What is evaluated

How do non-impostors choose their words across rounds, and how does each word affect the recognisability of the secret?

### Primary analysis

- Plot the average similarity to the secret in each of the three rounds.
- For each non-impostor within a game, subtract their round 1 similarity from their round 3 similarity. Report the mean of these differences with a two-sided confidence interval. A positive difference means the round 3 word was closer to the secret.

### Secondary analyses

- **Rank across rounds.** At the end of each round, rank the secret among the 450 candidates using all words spoken by non-impostors so far in that game. Plot the three ranks and summarise the change as the round 1 rank minus the round 3 rank. A positive change means the secret moved towards rank 1.
- **Rank change per turn.** Measure how much each non-impostor's word changes the rank. Summarise the mean change within each game and round, then average across games. Report how often the rank improves, stays the same or worsens. Consider the rank before the turn when comparing rounds, since a secret already ranked first has no room to move up.

When interpreting changes across rounds, consider which words have already been used and the rule against repetition. Inferring concealment would require additional evidence.

### Data required

Record the game and player identifiers, secret word, model where applicable, role, round, speaking position, accepted word and public history before each turn.

## RQ2 — Impostor behaviour

### What is evaluated

Does the impostor choose words that fit what the other players have said? Do those words get closer to the secret as more information becomes available?

### Primary hypothesis and analysis

- **Hypothesis.** Within the same round, impostors who speak later tend to say words closer to the secret.
- **Why speaking position matters.** The speaking order is randomised for each round. Each later position means the impostor has heard one more word from a non-impostor in that round.
- **Analysis.** Fit a linear regression with word–secret similarity as the outcome and speaking position and round as predictors. Treat round as categorical so that each round can have a different average level of similarity. Report how much similarity changes on average per position and give its confidence interval.

### Secondary analyses

- **Alignment with earlier words.** Compare the impostor's alignment with the actual history against alignment with histories from other games matched on round and number of words heard from other players.
- **Rank before the turn.** At comparable rounds and positions, examine whether a better rank based on the non-impostors' earlier words is associated with the impostor saying a word closer to the secret.
- **Rank trajectory and game outcome.** Plot the three end-of-round ranks by outcome. Distinguish impostors who escape identification, impostors who guess correctly and impostors who guess incorrectly. Compare the final rank and the change from round 1 to round 3 between correct and incorrect guesses among identified impostors. A game in which the impostor escapes identification has no final guess.

### Exploratory clustering

Use one observation per game, describing how the impostor chose words over the three rounds. Summarise each game with the impostor's mean proximity to the secret, mean alignment with earlier words where available, and change in proximity from round 1 to round 3.

After the primary analysis, use these measures to explore whether recurring profiles emerge across games. Check whether the groups remain similar when resampling whole games and read representative examples to see what the profiles capture. Describe any stable groups through their observed behaviour before considering strategic interpretations.

### Data required

Use the turn data recorded for RQ1. Also record whether the vote identified the impostor, the final guess and its correctness where applicable, and the game outcome.

## RQ3 — Differences between models within each role

### What is evaluated

Do individual models show different, recurring patterns in the words they choose when playing the same role?

### Analysis

| What to compare | How to compare it |
|---|---|
| **Typical behaviour** | Compare each model's proximity to the secret within the same role and at comparable rounds and speaking positions. For impostors, also compare alignment with earlier words using the reference in RQ2. |
| **Changes during play** | For non-impostors, compare the round 3 minus round 1 change in proximity across models. For impostors, compare how proximity varies with speaking position within a round. Use the same contrasts as in RQ1 and RQ2. |

Show how much these measures vary across games as well as their averages. A model may consistently align with earlier words even when its average proximity to the secret changes little across rounds. Interpret differences as tendencies of the models in the configurations tested.

If the [exploratory clustering](#exploratory-clustering) yields stable impostor profiles, report the proportion of each model's impostor games assigned to each profile. Use the same groups for all five models so that the proportions are comparable.

### Data required

Use the turn data recorded for RQ1 and RQ2, grouped by model and role.

## Shared metric definitions

Within each game, \(W\) denotes the secret word and \(a_i^t\) the accepted word from player \(i\) in round \(t\), following the [game formalisation](2.game_formalization.md). Let \(H_{i,t}^{\mathrm{other}}\) be the words spoken by other players and visible immediately before that turn, \(V\) the set of 450 candidate secret words, and \(e(w)\) the embedding of word \(w\). Define \(s(x,y)=\cos(e(x),e(y))\).

### Proximity to the secret and alignment with earlier words

| Measure | Definition | Unit |
|---|---|---|
| Proximity to the secret | \(P_{i,t}=s(a_i^t,W)\) | Spoken word |
| Alignment with earlier words | \(A_{i,t}=\operatorname{mean}_{c\in H_{i,t}^{\mathrm{other}}} s(a_i^t,c)\) | Spoken word |

Use the same embedding model for both roles. Leave \(A_{i,t}\) undefined when \(H_{i,t}^{\mathrm{other}}\) is empty.

### Secret-word recognisability

Let \(C\) be the words spoken by non-impostors so far in the current game. Score each candidate \(v\in V\) by

\[
S(v;C)=\frac{1}{\lvert C\rvert}\sum_{c\in C}s(v,c).
\]

Let \(R(W;C)\) be the rank of the secret after sorting candidates by decreasing \(S(v;C)\). Use average ranks for ties. Rank 1 is the best possible rank. Leave the rank undefined when \(C\) is empty.

For each word spoken by a non-impostor, let \(C_{\mathrm{before}}\) and \(C_{\mathrm{after}}\) be the histories of spoken words before and after the turn. Define rank improvement as

\[
\Delta R=R(W;C_{\mathrm{before}})-R(W;C_{\mathrm{after}}).
\]

Positive values indicate improved recognisability. Leave \(\Delta R\) undefined when the previous rank is unavailable. The ranking represents an offline observer with access to the candidate list. It uses the words spoken by the four non-impostors.

An association between final rank and guessing accuracy would indicate whether the offline ranking tracks guessing success. The impostor's private hypotheses remain unobserved.

## Human comparison for RQ1 and RQ2

Use the [matched subset of games](3.experimental_setup.md#3-human-comparison) to assess whether humans and LLMs show similar word-choice patterns under comparable conditions.

| Question | Primary contrast | Matched comparison |
|---|---|---|
| RQ1 — Non-impostors | Round-3 minus round-1 proximity | Compare the mean paired change for humans and LLMs using the same secrets. |
| RQ2 — Impostors | Change in proximity per speaking position within a round | Compare the round-adjusted position slopes for humans and LLMs using the same secrets. |

Use the same embeddings and metric definitions for both groups. If there are multiple LLM games for a matched secret, summarise their measures within the relevant role and turn grouping before pairing them with the human observations, so each secret has equal weight in the comparison. The full LLM sample can be used for the LLM-only analyses.

Compare impostor alignment with earlier words as a secondary analysis. For the rank analysis, use the same 450 candidates for both groups and interpret the rank as an offline measure of recognisability. Report the size of the matched sample and any differences in speaking order or participant composition. With a small human sample, treat the results as exploratory and discuss repeated participation when interpreting uncertainty.

## Uncertainty and interpretation

Report effect estimates with 95% bootstrap confidence intervals. For the LLM-only analyses, resample whole games. For the matched comparison, resample secret words together with all associated human and LLM games. Game-level resampling preserves dependence among turns within a game. The matched intervals do not account for dependence across games caused by repeated human participation.

Interpret patterns that recur across games as evidence of observable behavioural tendencies. Strategic interpretations should reflect the information available to the agent at the time of its action.

## Pilot checks

Check that the chosen embeddings capture plausible thematic associations between spoken words and secrets and that the logs provide the inputs needed to calculate each measure.
