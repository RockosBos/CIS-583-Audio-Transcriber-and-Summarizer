# T5 Bullet-Point Summarizer

Fine-tune a T5 model on your own GPU, then use it to turn any `.txt` file into a bulleted list of its key points.

```
Input:   data/input/article.txt
Output:  data/output/article_summary.txt

- City council approves plan to convert abandoned rail line into 12-mile trail.
- Project is expected to cost $18.4 million, mostly from state and federal grants.
- Some residents raise concerns about noise, privacy and crime.
```

## How it works

1. `train.py` fine-tunes a pretrained T5 model on the CNN/DailyMail news dataset. Each training example teaches the model to read an article and produce its key points, separated by a bullet marker token (`<extra_id_0>`).
2. `summarize.py` loads your saved model, splits long text into chunks that fit the model's input limit, generates bullets for each chunk, removes duplicates, and writes the result to a file.

## Requirements

- Python 3.9 or newer
- An NVIDIA GPU with a recent driver (4 GB VRAM or more for `t5-small`)
- About 2 GB of free disk space for the dataset download and model

## Project structure

```
t5-summarizer/
├── config.py            # settings: model name, lengths, paths
├── train.py             # fine-tunes T5 and saves it
├── summarize.py         # reads text files, writes bullet summaries
├── utils.py             # sentence-aware text chunking
├── requirements.txt
├── README.md
├── data/
│   ├── input/           # put your .txt files here
│   └── output/          # summaries are written here
└── models/
    └── t5-summarizer/   # created by train.py
```

Create the data and model folders:

```bash
mkdir -p data/input data/output models
```

## Setup

**1. (Recommended) Create a virtual environment**

```bash
python -m venv venv
source venv/bin/activate        # Linux/Mac
venv\Scripts\activate           # Windows
```

**2. Install PyTorch with CUDA support**

Go to [pytorch.org](https://pytorch.org/get-started/locally/), pick your OS, Pip, and your CUDA version, and run the command it gives you. Do this before the next step, since a plain `pip install torch` often installs a CPU-only build.

**3. Install the remaining packages**

```bash
pip install -r requirements.txt
```

**4. Confirm PyTorch can see your GPU**

```bash
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

This should print `True` and your GPU's name. If it prints `False`, see Troubleshooting.

## Usage

### Step 1: Train the model (one time)

```bash
python train.py
```

The first run downloads the dataset (about 1 GB) and the base T5 model. Training prints the loss every 100 steps, and the finished model is saved to `models/t5-summarizer/`.

Tip: for a quick first test, set `TRAIN_SAMPLES = 2000` in `config.py`. Once everything works, raise it for better results.

### Step 2: Add your text

Save plain UTF-8 `.txt` files into `data/input/`. Multi-paragraph, article-style text works best, since that matches the training data.

### Step 3: Summarize

```bash
python summarize.py                          # every .txt file in data/input/
python summarize.py data/input/article.txt   # one file
python summarize.py notes.txt -o out.txt     # custom output path
cat notes.txt | python summarize.py          # from stdin, prints to the screen
```

On Windows, use `type notes.txt | python summarize.py` for the stdin option.

## Settings (`config.py`)

| Setting | Default | What it does |
|---|---|---|
| `BASE_MODEL` | `t5-small` | Model to fine-tune. Use `t5-base` if you have 8 GB+ VRAM |
| `MAX_IN` | 512 | Max input tokens per chunk |
| `MAX_OUT` | 128 | Max tokens generated per chunk |
| `BATCH_SIZE` | 4 | Lower this if you run out of GPU memory |
| `EPOCHS` | 3 | Passes over the training data |
| `LR` | 3e-4 | Learning rate |
| `TRAIN_SAMPLES` | 10000 | Number of training articles used |

## Important: keep the prompt prefix consistent

The model is trained with the prefix `"list key points: "` in front of every article. The same prefix must be used in `summarize.py`. If you change the prefix, the bullet marker, or the output format in either file, **retrain the model**, because the saved model only knows the format it was trained on.

## Troubleshooting

**`torch.cuda.is_available()` is `False`**
You probably installed the CPU-only build of PyTorch. Uninstall it (`pip uninstall torch`) and reinstall using the command from pytorch.org. Also make sure your NVIDIA driver is up to date.

**CUDA out of memory**
Lower `BATCH_SIZE` first (try 2 or 1), then `MAX_IN` (try 384), or switch to `t5-small`.

**`HfUriError: Repository id must be 'namespace/name'`**
Use `abisee/cnn_dailymail` instead of `cnn_dailymail` in `load_dataset`. Upgrading `datasets` and `huggingface_hub` (`pip install -U datasets huggingface_hub`) can also help.

**Loss shows `nan`**
Lower `LR` to `1e-4`, or turn off mixed precision by setting `enabled=False` in the `torch.autocast` call.

**A bullet is just a word or two (like "on")**
This comes from a tiny leftover chunk at the end of the text. `utils.py` merges short tails into the previous chunk, and `summarize.py` skips bullets under four words. If it still happens, raise `max_length` in `generate()` or train on more samples.

**Bullets repeat or look generic**
Add `no_repeat_ngram_size=3` to `generate()` (already included), train on more samples or epochs, or move up to `t5-base`.

## Limitations

- The model is trained on news articles, so it works best on news-style text. Lists, code, or very short inputs give weaker results.
- `t5-small` produces headline-style bullets and can miss details. A larger model and more training data improve quality.
- Summaries are generated by a statistical model and can contain mistakes, so check anything important against the original text.