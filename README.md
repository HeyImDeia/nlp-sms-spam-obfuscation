# Robust SMS Spam Detection under Character-Level Obfuscation

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/HeyImDeia/nlp-sms-spam-obfuscation/blob/main/sms_spam_obfuscation.ipynb)

ARTI 501 Natural Language Processing, Section 9MA1, Group 9 (Instructor: Dr. Mohammed Mosuily),
Imam Abdulrahman Bin Faisal University. Project Option 1: Spam Detection.

| Team member | Student ID |
|---|---|
| Dhiyaa Abdu Madkhali (Leader) | 2230004228 |
| Salem Fahad Balkhair | 2230001995 |
| Mohammed Ayman Alshehab | 2230002264 |

The notebook accepts an English SMS message and returns **Spam** or **Not spam** with a confidence score. It
compares two methods, trained on clean messages only, as the share of obfuscated words in spam grows
(`free -> fr33`, `win -> w.i.n`, `claim -> clam`, `prize -> pirze`):

* **M1:** TF-IDF word n-grams + logistic regression (scikit-learn).
* **M2:** frozen `all-MiniLM-L6-v2` sentence embeddings (sentence-transformers) + logistic regression.

**Question.** As the proportion of obfuscated words in spam messages increases, which representation better
preserves macro F1 and spam recall? **Result.** Both methods reach a clean macro F1 of about 0.97 and the same
clean spam recall (0.927). At 30% obfuscation MiniLM scores slightly higher, but every paired bootstrap 95%
interval includes zero, so the hypothesis (TF-IDF degrades more) is not confirmed. See the notebook for the
full tables, error analysis and a near-duplicate sensitivity check.

## Run it on Google Colab (recommended)

1. Click **Open in Colab** above.
2. Choose **Runtime > Run all** (a CPU runtime is enough; the whole notebook takes a few minutes).
   The first Setup cell clones this repository into `/content/nlp-sms-spam-obfuscation`, so the data file and
   the saved models are available without any upload.
3. Scroll to **Try it**, type a message in the form on the right of the cell and run the cell. Empty input
   shows a prompt instead of a prediction.
4. Fresh-session check: **Runtime > Disconnect and delete runtime**, then **Run all** again. All CSV files in
   `outputs/` are reproduced exactly; `outputs/run_record.json` lists a SHA-256 hash for each of them.

Alternative: upload `sms_spam_obfuscation.ipynb` and `data/SMSSpamCollection` to Colab yourself; the loader
also accepts the file uploaded next to the notebook.

## Run it locally (Jupyter)

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate      Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt jupyter
jupyter notebook sms_spam_obfuscation.ipynb      # then Run all
```

`requirements.txt` pins the package versions of the Colab runtime used for the reported run (Python 3.13).
The MiniLM weights are downloaded once from the Hugging Face Hub.

## Repository contents

| Path | Content |
|---|---|
| `sms_spam_obfuscation.ipynb` | the notebook, with the outputs of the reported Colab run |
| `data/SMSSpamCollection` | UCI SMS Spam Collection, unchanged (SHA-256 `7d039a24a6083ed9ef0f806ebad56bbb976e3aeb8de05669173bfdc4996c239d`); `data/readme_UCI.txt` is the original UCI readme |
| `models/m1.joblib`, `models/m2_lr.joblib` | trained M1 pipeline and M2 classifier, loaded by the Try it cell after a restart |
| `outputs/` | every table (CSV) and figure (PNG) of the report, plus `run_record.json` |
| `requirements.txt` | pinned package versions |
| `team_input.md` | the team's own labelled examples, read by the notebook |

## Sources

Data: T. A. Almeida and J. M. Gómez Hidalgo, SMS Spam Collection, UCI Machine Learning Repository,
https://archive.ics.uci.edu/dataset/228/sms+spam+collection. Pretrained weights:
https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2 (Apache-2.0). The notebook's Sources section
lists all papers, libraries and the AI assistance used.
