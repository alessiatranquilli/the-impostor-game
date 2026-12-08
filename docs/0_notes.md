## Reference papers:
* Measuring Large Language Models’ Adversarial Behavior in Social
Deduction Games
* MARBO: Relational Belief Grounding for LLM Agents
in Social Deduction Games
* Multicultural Spyfall: Assessing LLMs through a Dynamic Multilingual Social Deduction Game

### Word embeddings

- **Bojanowski et al. (2017), _Enriching Word Vectors with Subword Information_ (TACL).** Introduces fastText's use of character n-grams to construct word vectors in a Skip-gram model. Cite this paper when describing the subword representation. [Paper](https://aclanthology.org/Q17-1010/)
- **Grave et al. (2018), _Learning Word Vectors for 157 Languages_ (LREC).** Documents the pretrained English fastText model used in the embedding comparison (`cc.en.300.bin`). It provides 300-dimensional vectors trained on Common Crawl and Wikipedia with position-weighted CBOW and character 5-grams. Cite this paper for the pretrained vectors used in the notebook. [Paper](https://aclanthology.org/L18-1550/) · [Model documentation](https://fasttext.cc/docs/en/crawl-vectors.html)


## Dataset sources

- **Imposter Game Word Generator.** The English word packs provide the pool used to sample the 450 secret words. See the [sampling procedure](3.experimental_setup.md#2-secret-word-selection). [Website](https://impostergamewordgenerator.com/)

## Selection of the semantic judge

We tested four local models through Ollama to decide whether a non-impostor's proposed word is a direct synonym or morphological variant of the secret. Gemma 3 4B was screened on eight word pairs. The other three models were compared on the same 100 manually labelled pairs in the [judge test script](../experiments/test_gemma_judge.py).

| Ollama model | Agreement with manual labels | Forbidden words correctly rejected | Allowed words correctly accepted |
|---|---:|---:|---:|
| `gemma3:4b` | 4/8 after correcting the label for `mouse` / `rat` | 0/2 | 4/6 |
| `gemma4:e2b` | 89/100 in the first run, 91/100 in the second | 44/50, then 41/50 | 45/50, then 50/50 |
| `qwen3.5:4b` | 94/100 | 45/50 | 49/50 |
| `gemma4:e4b` | **98/100** | **48/50** | **50/50** |

We selected **Gemma 4 E4B** for the pilot. On the shared set, it accepted all allowed words and rejected the most forbidden words. Its two disagreements were `livestream` / `live broadcast` and `vacuum` / `vacuum cleaner`. The Gemma 3 screening used different pairs. The pasted logs did not capture elapsed times or consistently identify the thinking setting, so the results describe the recorded runs. Check latency and agreement on new pairs during the pilot.

## Research questions
### RQ1 – What behavioural strategies do LLM agents exhibit when playing as non-impostors in a social deduction game?

Valutare come i modelli scelgono le parole per:
- Comunicare indirettamente di conoscere la parola segreta.
- Evitare di renderla troppo evidente all'impostore.
- Individuare l'impostore analizzando gli indizi degli altri giocatori.
Si possono analizzare la similarità semantica con la parola segreta, la specificità degli indizi e la capacità di individuare correttamente l'impostore.

### RQ2 – What behavioural strategies do LLM agents exhibit when playing as impostors in a social deduction game?

Valutare come i modelli cercano di:
- Dedurre la parola segreta dagli indizi degli altri giocatori.
- Produrre parole coerenti con quelle già pronunciate, senza conoscere la parola segreta.
- Evitare di essere identificati dagli altri giocatori.
Si possono analizzare la similarità semantica con gli indizi precedenti, la progressiva vicinanza alla parola segreta e la probabilità di essere identificati.

### RQ3 – Do different LLMs exhibit distinct behavioural patterns and strategic tendencies in a social deduction game?

Valutare se i diversi modelli:
- Presentano comportamenti ricorrenti quando giocano nello stesso ruolo.
- Tendono a utilizzare determinate strategie più frequentemente.
- Si differenziano nella scelta delle parole, nella capacità di individuare l'impostore e nella capacità di dedurre la parola segreta.
- Mostrano prestazioni e comportamenti diversi a seconda del ruolo assegnato.
Si potrebbero confrontare le metriche comportamentali e i risultati ottenuti dai singoli modelli, verificando se emergono pattern specifici e statisticamente significativi.

### RQ4 – How does access to shared gameplay history affect the behaviour of LLM agents across repeated games?

Utilizzando sempre gli stessi cinque modelli e rendendo disponibile la cronologia delle partite precedenti, valutare se:
- I modelli riconoscono comportamenti ricorrenti degli altri giocatori.
- Modificano il proprio comportamento in base alle esperienze precedenti.
- Emergono forme di adattamento reciproco tra i modelli.
Si confronterebbero partite con accesso alla cronologia condivisa e partite senza memoria, analizzando l'evoluzione dei comportamenti e delle prestazioni.

