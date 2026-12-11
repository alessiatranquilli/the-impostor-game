# Evaluation Methodology

Analyse the [main experiment](3_experimental_setup.md#3-number-of-llm-games-and-role-assignment) in two parts. RQ1 covers words played during the game. RQ2 covers the first vote. Pool observations across models first, then repeat the same comparisons by model. Keep pilot and main experiment results separate.

## RQ1 — Word choice during the game

**Research question.** How do the words chosen by non-impostors and impostors relate to the secret and to the public history, and how does the recognisability of the secret change as the game progresses?

### Measures shared by both roles

Let \(w_t\) be the accepted word at speaking turn \(t\), \(w_s\) the secret, and \(e(w)\) the unit-normalised embedding of a word or permitted compound. Use the same embedding model for all words and roles.

| Measure | Definition | What it captures |
|---|---|---|
| Proximity to the secret | \(S_t = \cos(e(w_t), e(w_s))\) | How close the word is to the secret. |
| Alignment with the history | \(H_t = \cos(e(w_t), c_t)\) | How close the word is to the overall theme of the preceding words. |
| Difference in proximity | \(S_t - H_t\) | Whether the word is closer to the secret or to the centre of the history. |

Let \(\mathcal{H}_t\) be the sequence of accepted words visible before turn \(t\). Include words from all players, including the current player's earlier words and the impostor's words where present. Compute the history centroid as the mean of the word vectors:

\[
c_t = \frac{1}{|\mathcal{H}_t|}\sum_{h\in\mathcal{H}_t}e(h).
\]

Calculate one cosine with this centroid. Each preceding word has equal weight and its position does not affect the average. Leave \(H_t\) and \(S_t-H_t\) undefined when the history is empty or the centroid has zero norm. Report the two similarities alongside their difference, since a small difference can arise when both are high or both are low.

### RQ1a — Non-impostors

**What is evaluated.** Do non-impostors stay close to the secret or follow the theme already present in the public history? Does this balance change across rounds?

- Calculate \(S_t\), \(H_t\) and \(S_t-H_t\) for each accepted word. Compute the gap only for turns where both similarities are available.
- Report each measure by round. Average across the available non-impostors within each game and round, then average the game-level values. Report the number of contributing games and turns.
- Compare round 3 with round 1 within each player and game. Use pairs where the relevant measure is defined in both rounds. Average the paired changes within each game and then across games.
- Inspect a few real games after summarising the results. A table of words in speaking order or a plot of their similarity scores can illustrate a shift from one aspect of the secret to another, such as from bicycle parts to places where a bicycle is used. Interpreting an aspect requires reading the words themselves.

### RQ1b — Impostors

**What is evaluated.** Do impostor words align with the public history and move closer to the secret over the three rounds? Is a larger move towards the secret associated with a correct guess?

- Use the same per-turn measures and round 3 minus round 1 contrasts as in RQ1a. Each game contributes one impostor trajectory.
- Compare the impostor's round 3 minus round 1 change in proximity to the secret between correct and incorrect guesses. Treat \(S_t\) as an offline measure, since the impostor does not know the secret.
- Pool official and post-game guesses by correctness for the comparison. Keep missing or failed guesses separate from incorrect ones.

### RQ1c — Recognisability of the secret

**What is evaluated.** As words accumulate, does the secret move towards the top of the candidate list? Do correct guesses in the observed games tend to have a final rank closer to 1?

- After each accepted non-impostor word, update a second centroid using **only the words from non-impostors** accepted so far in that game. The rank stays the same on an impostor turn. Leave it undefined when the history of non-impostor words is empty or when the centroid has zero norm.
- Score each candidate in the fixed set of 450 secret words by its cosine similarity to that centroid. Sort scores in descending order and use average ranks for ties. Rank 1 is the most recognisable position.
- Plot rank across turns and report the cumulative rank at the end of each round. Summarise the change as end-of-round-1 rank minus end-of-round-3 rank, so a positive value indicates an improvement.
- Pool official and post-game guesses by correctness. Compare final ranks and rank changes between correct and incorrect guesses and report how many games contribute to each group. The ranking represents an offline observer with access to the candidate list.
- Show one game with a correct guess and one with an incorrect guess. Compare their rank trajectories and report the guess and game outcome separately.

### Data required

Record the game identifier, secret word, player IDs, roles and models, speaking order, round, speaking position, accepted words and public history before each turn. Record the voting outcome, whether the impostor was identified, the official or post-game guess and its correctness, and the final outcome. Use games with three complete speaking rounds for round trajectories and contrasts.

## RQ2 — Choice of player to vote for

**Research question.** Are the distance of a player's words from the secret, a large change in that distance, or a shift in the words themselves associated with receiving votes as the suspected impostor? Are the same measures associated with the player's actual role?

### Player-level measures

Let \(w_{p,r}\) be the word accepted from player \(p\) in round \(r\). Define cosine distance as \(D(x,y)=1-\cos(e(x),e(y))\), which ranges from 0 to 2.

| Measure | Definition | What to identify in each game |
|---|---|---|
| Maximum distance from the secret | \(\max_{r=1,2,3}D(w_{p,r},w_s)\) | The player whose most distant word was furthest from the secret. |
| Change in distance to the secret | \(\Delta D_p=D(w_{p,1},w_s)-D(w_{p,3},w_s)\) | The largest positive change for the strongest approach and the most negative change for the strongest retreat. If a direction is absent, mark it as absent. |
| Distance between the first and third words | \(D(w_{p,1},w_{p,3})\) | The player whose two words were furthest apart in the embedding space. |

The signed change measures how far a player moves towards or away from the secret. For example, a player who moves from a distance of 0.9 to 0.3 has \(\Delta D_p=0.6\). A player whose two distances are both 0.1 has \(\Delta D_p=0\). Plot distances with round on the horizontal axis and distance to the secret on the vertical axis to illustrate the two trajectories. Calculate the measures in the full embedding space.

### Votes received and actual role

- Use the **first vote only**. Include games with all three speaking rounds and a complete first ballot. The second vote depends on the first ballot and has a restricted candidate list.
- For each measure, identify the relevant extreme across the five players in the game. Treat the strongest approach and the strongest retreat as separate summaries of the signed change.
- For each player identified by a measure, count **how many first-round votes they received**, from 0 to 4, and record their actual role. Report the distribution of vote counts and how often the identified player was the actual impostor. Record tied extrema explicitly and report how often they occur.
- Pool votes across all models first. Then repeat the comparison by voting model. For example, count how often a model votes for the player who approached the secret most among games where that player is eligible for its vote.
- The analysis uses the actual secret to calculate distances. Interpret associations with votes in light of which voters knew the secret and treat possible strategic explanations as interpretations of observed patterns.

### Data required

Record the three accepted words per player in order, the secret, player roles and model IDs, and the first ballot as individual voter-to-candidate records. Use votes received as the response for the vote analysis and the actual role for the separate role comparison.

## Comparison by model

Reuse the pooled measures to examine variation between models. In RQ1, group by the model **speaking** and compare within the same role. In RQ2, group by the model **voting** and report how often it selects candidates with each measured pattern. Report sample sizes for each comparison.

## Descriptive reporting and interpretation

Summarise the observed games using means, counts, proportions, and vote-count distributions as appropriate. Report the number of games or other observations contributing to each statistic. Interpret the results within the games analysed.

Use repeated patterns as evidence of observable behaviour. A large approach towards the secret may be consistent with using public information, but a trajectory alone does not establish how the model arrived at its choice.

## Pilot checks

Check that the embeddings represent plausible thematic associations and that the logs provide the public words visible at each turn, individual first-round votes and the type and correctness of each guess. Keep incomplete games available for diagnosing errors and report how many games are excluded from each analysis.
