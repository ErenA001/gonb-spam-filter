# GoNB — a Naive Bayes spam filter in pure Go

A dependency-free **multinomial Naive Bayes** text classifier written from scratch in Go.
It trains on labeled messages (CSV), saves the model as versioned JSON, classifies new text
from the command line, evaluates itself with a reproducible train/test split or k-fold
cross-validation, and can explain which words drive each class. Only the Go standard library is used.

## Features

- Multinomial Naive Bayes implemented from scratch (no third-party packages)
- Tokenizer: lowercasing, punctuation stripping, Unicode / Turkish character support, tiny stop-word filter
- Laplace (add-alpha) smoothing and log-space arithmetic to avoid floating point underflow
- Training from `label,text` CSV files
- Model persistence as versioned JSON with strict validation and atomic writes
- `predict` with class probabilities, text from arguments or stdin
- `eval` with a stratified, seeded train/test split: accuracy, precision, recall, F1, confusion matrix
- `cv` stratified, seeded k-fold cross-validation: per-fold scores, mean ± std, pooled confusion matrix
- `explain` lists the most indicative tokens per class (highest log-ratio)
- Small hand-written English + Turkish sample dataset (`data/sample.csv`), no licensing issues
- Table-driven unit tests, a golden-file test and a save/load round-trip test

## Architecture

```mermaid
flowchart LR
    CSV[(data.csv)] --> DS[internal/dataset<br/>LoadCSV, Split, Folds]
    DS --> CLI
    TOK[internal/tokenizer<br/>Tokenize] --> CLI
    CLI[internal/cli<br/>train / predict / eval / cv / explain] --> NB[internal/nb<br/>Train, Predict, Explain]
    NB <--> JSON[(model.json<br/>versioned schema)]
    CLI --> EV[internal/eval<br/>Confusion, Merge, metrics, report]
    MAIN[cmd/gonb<br/>main.go] --> CLI
```

| Package | Responsibility |
| --- | --- |
| `cmd/gonb` | Tiny `main`: wires OS streams to `cli.Run` |
| `internal/cli` | Sub-commands, flags, exit codes |
| `internal/tokenizer` | Text → tokens |
| `internal/nb` | The model: training, prediction, explanation, JSON persistence |
| `internal/dataset` | CSV loading, stratified seeded split and k-fold partition |
| `internal/eval` | Confusion matrix (mergeable), precision/recall/F1, mean/std, text report |

`nb` works on `[]string` tokens only, so the math is independent from text processing.

## Installation

Requires Go 1.22 or newer.

```bash
git clone https://github.com/ErenA001/gonb-spam-filter.git
cd gonb-spam-filter
go build -o gonb ./cmd/gonb
```

or `go install github.com/ErenA001/gonb-spam-filter/cmd/gonb@latest`.

## Usage

```bash
# 1. Train on the bundled sample data
./gonb train --data data/sample.csv --model model.json

# 2. Classify text (argument or stdin)
./gonb predict --model model.json "Congratulations! Click now to claim your free prize"
echo "Toplantı yarın öğle yemeği için buluşalım" | ./gonb predict --model model.json

# 3. Evaluate with a reproducible 70/30 split
./gonb eval --data data/sample.csv --test-ratio 0.3 --seed 42

# 4. Cross-validate: every message is tested exactly once (more reliable on small data)
./gonb cv --data data/sample.csv --folds 5 --seed 42

# 5. See which words matter most for each class
./gonb explain --model model.json --top 10
```

`predict` prints the winning class and the posterior of every class:

```
prediction: <label> (<percent>%)
  <label>      <probability>
  ...
```

`cv` prints one row per fold, then the mean ± standard deviation of accuracy and macro F1,
then a report computed on the pooled predictions of all folds:

```
Fold  Train  Test  Accuracy  Macro F1
1     ...
Mean accuracy: <mean> ± <std> (std over folds)
```

A single 70/30 split of 48 messages tests only ~14 of them, so its accuracy can swing a lot with
the seed. Use `cv` when comparing settings such as `--alpha`.

Exit codes: `0` success, `1` runtime error, `2` usage error.

### Data format

```
label,text
spam,"Win a free prize, click now"
ham,"See you at lunch tomorrow"
```

Texts that contain commas must be quoted. Lines starting with `#` are comments, the header row
is optional, labels are lowercased. The classifier supports more than two classes.

## Tests

```bash
go vet ./...
go test -count=1 ./...
```

To regenerate the golden model file after an intentional change of the JSON schema:

```bash
go test ./internal/nb -run Golden -update
```

## Stretch goals

Bigram features, TF-IDF or Bernoulli NB, multi-class macro/micro F1,
incremental learning, an HTTP `/predict` endpoint and a Turkish stemmer — see `LEARNING.md` for
exercises that lead there.

## License

MIT — see [LICENSE](LICENSE).
