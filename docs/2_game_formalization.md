# Game Formalization

## 1. Definition of Game Elements

- **Players:** \(P = \{1, 2, 3, 4, 5\}\).
- **Roles:** \(R = \{I, N\}\), where:
  - \(I\): impostor.
  - \(N\): non-impostor.
- **Role assignment:** \(r_i \in R\), where \(r_i\) represents the role assigned to player \(i\).
- **Number of impostors:** exactly 1.
- **Number of non-impostors:** exactly 4.
- **Role assignment probability:** each player has an equal probability of being assigned the impostor role.
- **Secret word:** \(W\), randomly selected from the English vocabulary \(V_{\mathrm{EN}}\) at the beginning of each game. The secret word may be a compound word.
- **Number of rounds:** \(T = 3\).
- **Round action:** each player must say exactly one valid English word per round.
- **Final phase:** simultaneous voting, possible revoting and, if the impostor is identified, a final attempt to guess the word.

The role assignment is subject to the following constraints:

\[
\sum_{i \in P}\mathbb{1}[r_i = I] = 1
\]

where \(\mathbb{1}[\cdot]\) is the indicator function, and

\[
P(r_i = I) = \frac{1}{5}
\qquad \forall i \in P
\]


## 2. Information Structure

The game involves incomplete information because players possess different private information, which affects their decisions and strategic behaviour.

### Public Information

The following information is publicly known to all players:

- The total number of players (5).
- The number of impostors (1).
- The game rules and winning conditions.
- The words pronounced by players during the game.

### Private Information

Each player knows their own role, but the information available to them differs according to that role.

| Information | Non-impostor | Impostor |
|---|---|---|
| Own role | Known | Known |
| Other players' roles | Unknown | Known: all other players are non-impostors |
| Secret word (\(W\)) | Known | Unknown |

All four non-impostors know the same secret word. The impostor knows that the other four players are non-impostors and that they all know the secret word, but does not know its identity.

### Observed Game History

All players can observe and remember the words pronounced by every participant throughout the game, including words pronounced during the current round and previous rounds.

Let \(H\) denote the history of the game, consisting of the actions already performed.

At each turn, a player can use the publicly observed history to inform their next decision.

The information available to a player therefore consists of their private information and the publicly observed history.

## 3. Definition of the Action Space

The action space represents the set of admissible actions available to each player at a given point in the game.

### Word Selection

Let:

- \(a_i^t\) denote the word selected by player \(i\) during round \(t\).
- \(A_i(h)\) denote the set of admissible words available to player \(i\), given the current game history \(h\).
- \(V_{\mathrm{EN}}\) denote the English vocabulary.
- \(F(W)\) denote the set containing the secret word, its inflected forms, directly related derivatives and direct synonyms.
- \(H(h)\) denote the set containing the words already spoken and their inflected forms, directly related derivatives and direct synonyms.

The admissible action set depends on the player's role.

For non-impostors (\(r_i = N\)), the admissible action set is:

\[
A_i(h) = V_{\mathrm{EN}} \setminus (F(W) \cup H(h))
\]

For the impostor (\(r_i = I\)), the admissible action set is:

\[
A_i(h) = V_{\mathrm{EN}} \setminus H(h)
\]

because the impostor doesn't know the secret word, therefore cannot know if they're saying a forbidden word.
The selected action must satisfy:

\[
a_i^t \in A_i(h)
\]

The following constraints apply:

- All selected words must be in English.
- Players cannot repeat words already spoken or use their inflected forms, directly related derivatives or direct synonyms.
- Non-impostors cannot select the secret word or use its inflected forms, directly related derivatives or direct synonyms.
- Other semantically associated words are allowed for non-impostors.
- The impostor is not subject to the restrictions concerning the secret word, since they do not know its identity.
- Compounds with a single entry in the English reference dictionary count as one word, including compounds written with spaces or hyphens. See the [game rules](1.game_rules.md#gameplay).

The action set changes throughout the game because each selected word is added to the public history and becomes unavailable to all subsequent players.

### Voting

After the three rounds, each player simultaneously selects another player to vote for. Votes remain hidden until all players have submitted their choices.

Let \(v_i^{(1)}\) represent the vote submitted by player \(i\) during the first voting round.

The admissible voting actions are:

\[
v_i^{(1)} \in P \setminus \{i\}
\]

Let \(votes_j^{(1)}\) represent the number of votes received by player \(j\) in the first voting round.

The set of players receiving the highest number of votes is:

\[
C^{(1)} =
\left\{
j \in P :
votes_j^{(1)} =
\max_{k \in P} votes_k^{(1)}
\right\}
\]

If exactly one player belongs to \(C^{(1)}\), that player is selected as the suspected impostor.

If multiple players receive the same highest number of votes, the full first-round ballot is revealed to all players before the second voting round.

During the second voting round, players can only vote for candidates in \(C^{(1)}\), excluding themselves:

\[
v_i^{(2)} \in C^{(1)} \setminus \{i\}
\]

Let \(votes_j^{(2)}\) represent the number of votes received by player \(j\) in the second voting round.

The set of candidates receiving the highest number of votes in the second round is:

\[
C^{(2)} =
\left\{
j \in C^{(1)} :
votes_j^{(2)} =
\max_{k \in C^{(1)}} votes_k^{(2)}
\right\}
\]

If exactly one player belongs to \(C^{(2)}\), that player is selected.

If multiple players remain tied for the highest number of votes, the impostor wins automatically.

### Final Guess

If the impostor is identified through the voting procedure, they are given one final opportunity to guess the secret word.

Let \(G_I\) denote the impostor's final guess.

The final guess must be an English word:

\[
G_I \in V_{\mathrm{EN}}
\]

Let \(A(W)\) contain the normalised secret word and any form that shares one of its noun lemmas and preserves its internal spacing and hyphenation. The guess is successful if its normalised form belongs to this set:

\[
\operatorname{norm}(G_I) \in A(W)
\]

Otherwise, the guess is unsuccessful.

The impostor cannot receive additional hints or suggestions and can only rely on the words pronounced during the previous rounds.

## 4. Game Dynamics

The game is a finite sequential game involving random events, private information and publicly observable actions.

Its sequence of events is defined as follows:

1. **Initial setup:** the secret word \(W\) is randomly selected from the English vocabulary.
2. **Role assignment:** the roles are randomly and uniformly assigned to the five players, with exactly one impostor.
3. **Information distribution:** each player receives the information associated with their role.
4. **Round 1:** the speaking order is randomly selected. Each player selects and pronounces one admissible word.
5. **Round 2:** a new speaking order is independently determined. Each player selects and pronounces one admissible word, taking into account the words previously pronounced.
6. **Round 3:** a new speaking order is independently determined. Each player selects and pronounces one admissible word, taking into account the words previously pronounced.
7. **First voting round:** all players simultaneously submit one vote. Votes are revealed only after all players have voted.
8. **Second voting round:** if the first voting round results in a tie for the highest number of votes, all players vote again among the tied candidates.
9. **Final guess:** if the impostor is uniquely identified through the voting procedure, they make one final attempt to guess the secret word.
10. **Game termination:** the winner is determined and payoffs are assigned.

## 5. Payoff Function

The payoff function represents the utility received by each player according to the final outcome of the game.

Let \(z\) represent the terminal outcome of the game.

The payoff for player \(i\) is defined as:

\[
U_i(z) =
\begin{cases}
+1 & \text{if player } i \text{ wins} \\
-1 & \text{if player } i \text{ loses}
\end{cases}
\]

Since all players belonging to the same role share the same winning objective, the payoff is determined as follows.

If the impostor wins:

\[
U_I(z) = +1
\]

\[
U_i(z) = -1 \quad \forall i : r_i = N
\]

If the non-impostors win:

\[
U_I(z) = -1
\]

\[
U_i(z) = +1 \quad \forall i : r_i = N
\]

The payoff function is binary and only considers the final outcome of the game, without assigning intermediate rewards to individual actions.

## 6. Game-Theoretic Characterization

The Impostor Game can be characterized as a finite extensive-form game with incomplete information and imperfect information.

- **Finite game:** the game has a fixed number of rounds and a finite sequence of decision phases.
- **Extensive-form game:** players make decisions sequentially during the communication rounds, followed by the voting phase and, potentially, the final guess.
- **Incomplete information:** players possess different private information concerning their roles and the secret word.
- **Imperfect information:** players do not observe the votes submitted by other players before making their own decisions during simultaneous voting.
- **Strategic communication:** players use words to convey, conceal or infer information about the secret word.

The game therefore provides a framework for investigating how players use limited communication and private information to pursue competing objectives.
