# N-Gram Predictor

This project trains an n-gram language model from raw text files, saves model artifacts, and runs prediction from a single CLI entry point.

## Requirements

- Python 3.10+
- Install dependencies from requirements.txt

## Setup

1. Clone the repository.

   <pre><code>git clone https://github.com/your-username/ngram-predictor.git
cd ngram-predictor</code></pre>

2. Create and activate an Anaconda environment.

   <pre><code>conda create -n ngram-predictor python=3.10 -y
conda activate ngram-predictor</code></pre>

3. Install dependencies.

   <pre><code>pip install -r requirements.txt</code></pre>

4. Populate config/.env with the required variables:

   <pre><code>TRAIN_RAW_DIR=data/raw/train/
EVAL_RAW_DIR=data/raw/eval/
TRAIN_TOKENS=data/processed/train_tokens.txt
EVAL_TOKENS=data/processed/eval_tokens.txt
MODEL=data/model/model.json
VOCAB=data/model/vocab.json
UNK_THRESHOLD=3
TOP_K=3
NGRAM_ORDER=4
# LOG_LEVEL=INFO</code></pre>

5. Download raw .txt files and place them in the correct folders.

   - Training books (4 .txt files): data/raw/train/
   - Evaluation book (1 .txt file, extra credit): data/raw/eval/

## Usage

Run each step from main.py using --step.

1. Normalize/tokenize training data.

   <pre><code>python main.py --step prepare-train</code></pre>

2. Normalize/tokenize evaluation data (extra credit).

   <pre><code>python main.py --step prepare-eval</code></pre>

3. Train the n-gram model.

   <pre><code>python main.py --step train</code></pre>

4. Run prediction.

   <pre><code>python main.py --step predict --prompt "Once upon"</code></pre>

5. Evaluate model quality (extra credit).

   <pre><code>python main.py --step evaluate</code></pre>

If Streamlit UI is implemented, launch it separately:

<pre><code>streamlit run src/ui/app.py</code></pre>

## Project Structure

<pre><code>ngram-predictor/
|-- config/
|   `-- .env
|-- data/
|   |-- raw/
|   |   |-- train/          # Four training books (.txt)
|   |   `-- eval/           # One evaluation book (.txt) - extra credit only
|   |-- processed/
|   |   |-- train_tokens.txt
|   |   `-- eval_tokens.txt # Extra credit only
|   `-- model/
|       |-- model.json      # Generated - do not commit
|       `-- vocab.json      # Generated - do not commit
|-- src/
|   |-- data_prep/
|   |   `-- normalizer.py      # Normalizer class
|   |-- model/
|   |   `-- ngram_model.py     # NGramModel class
|   |-- inference/
|   |   `-- predictor.py       # Predictor class
|   |-- ui/
|   |   `-- app.py             # PredictorUI class          # Extra credit
|   `-- evaluation/
|       `-- evaluator.py       # Evaluator class            # Extra credit
|-- main.py                    # Single entry point - CLI and wiring
|-- tests/
|   |-- test_data_prep.py      # Extra credit
|   |-- test_model.py          # Extra credit
|   |-- test_inference.py      # Extra credit
|   |-- test_ui.py             # Extra credit
|   `-- test_evaluation.py     # Extra credit
|-- .gitignore
|-- requirements.txt
`-- README.md</code></pre>
