# Running this project on Windows, step by step

This guide assumes Windows 10 or 11, a Command Prompt, and nothing else set up.
Do the steps in order. Each step tells you what you should see before you move on.

You will use **two terminal windows** at the same time near the end: one for the API,
one for the web app. That is normal, not a mistake.

---

## Step 0 - Put the folder somewhere simple

1. Unzip the project so the folder is at:

   `C:\Users\mansi\Downloads\Review-Sentiment-Classifier`

2. Open that folder in File Explorer and check you can see `api.py`, `app.py`,
   `requirements.txt`, `src`, `Models` and `notebooks` directly inside it.

   If you instead see another folder inside a folder, go one level deeper and work from
   the folder that contains `api.py`.

**Why this path:** short paths with no spaces avoid most Windows Python problems.

---

## Step 1 - Open a Command Prompt in that folder

1. Open the folder in File Explorer.
2. Click once in the address bar at the top (the bar that shows the path).
3. Type `cmd` and press Enter.

A black window opens with a line like:

```
C:\Users\mansi\Downloads\Review-Sentiment-Classifier>
```

Everything below is typed into that window, one line at a time, pressing Enter after each.

---

## Step 2 - Check Python

```
python --version
```

**You should see** something like `Python 3.13.2`.

If you see `'python' is not recognized`, install Python from python.org and tick
"Add python.exe to PATH" during setup, then close the window and start again from Step 1.

---

## Step 3 - Install the libraries (once)

```
pip install -r requirements.txt
```

**You should see** lines ending with `Successfully installed ...` and no red text.

This takes a few minutes the first time. You do not need to repeat it unless you move the
project or change `requirements.txt`.

---

## Step 4 - Train the model (once, about 5 to 15 minutes)

```
python -m src.train
```

**What happens:**

- The first time, it downloads the dataset into a `data` folder (about 50 MB). You will
  see `downloading https://huggingface.co/...`.
- Then it prints one line per model as it trains, for example:

```
  Logistic Regression        accuracy 0.9250   macro F1 0.9250   fit 1.2s
  Random Forest              accuracy 0.8712   macro F1 0.8712   fit 92.4s
```

- At the end it prints the comparison table and a report per class.

**You should see** a table like that and, when it finishes, your prompt comes back.

**What it creates:** everything inside `Models/` - the trained model file, the metrics,
the comparison table and the pictures. You only need to run this once. Run it again only
if you change the code.

The numbers on your laptop will differ slightly from the ones in the README, because
training is randomised and the library versions are not identical. That is expected.

---

## Step 5 - Terminal 1: start the API

Open a **second** Command Prompt in the same folder (repeat Step 1 in a new window), then:

```
python api.py
```

**You should see:**

```
Sentiment API on http://127.0.0.1:5000  (Ctrl+C to stop)
 * Running on http://127.0.0.1:5000
```

Leave this window open. If you close it, the API stops and the web app will show
"Could not reach the API".

**Quick check:** open http://127.0.0.1:5000/health in your browser. You should see
something like:

```json
{"status": "ok", "model": "Logistic Regression", "labels": ["negative", "positive"], "trained_on_rows": 160000}
```

If Windows shows a firewall prompt, click **Allow access**.

---

## Step 6 - Terminal 2: start the web app

In your **other** Command Prompt window (the one that is free):

```
python -m streamlit run app.py
```

(Use `python -m streamlit run app.py` rather than plain `streamlit run app.py`. It works
even when the `streamlit` command is not on your PATH.)

**You should see:**

```
  You can now view your Streamlit app in your browser.
  Local URL: http://localhost:8501
```

Your browser opens by itself. If it does not, open http://localhost:8501.

**In the page:**

1. In the left sidebar, click **Check API**. You should see
   `Connected - model: Logistic Regression`. This proves the two processes are talking.
2. Click **Negative sample**, then **Predict sentiment**. You should see
   **Negative** in red with a confidence percentage and two score bars.
3. Paste any review of your own and predict again.

---

## Step 7 - Open the notebook (optional, for the write-up)

```
python -m jupyter notebook notebooks/sentiment_analysis.ipynb
```

Run the cells from top to bottom with Shift+Enter. The model comparison section retrains
all six models (slow). To see the saved results instead, set `TRAIN_MODELS_HERE = False`
in the second cell.

---

## Stopping everything

- In each terminal window, press `Ctrl+C`.
- Close the browser tab.

---

## If something goes wrong

| What you see | What it means | Fix |
|---|---|---|
| `'python' is not recognized` | Python is not on PATH | Reinstall Python with "Add python.exe to PATH" ticked, reopen the terminal |
| `ModuleNotFoundError: No module named 'flask'` (or streamlit, xgboost) | Libraries not installed in this Python | Run `pip install -r requirements.txt` again in the same window |
| `No saved model at ...Models\sentiment_model.joblib` | You have not trained yet | Run `python -m src.train` |
| `OSError: [WinError 10048] ... address already in use` | Something is already using port 5000 | Run `python api.py --port 5001`, and change the API URL in the sidebar to `http://127.0.0.1:5001` |
| App shows "Could not reach the API" | Terminal 1 is closed or the API crashed | Start `python api.py` again, keep it open, click Check API |
| `streamlit` is not recognized | Script folder not on PATH | Use `python -m streamlit run app.py` |
| Download of the dataset fails | No internet, or a proxy | Connect to the internet and run `python -m src.train` again; it resumes the download |

---

## The 60-second demo, if someone asks

1. "The API is running here" - show terminal 1 and the `/health` page.
2. "The web app calls it over HTTP, it does not load the model itself" - show the sidebar
   Check API result.
3. Paste a negative review, predict, point at the confidence.
4. Paste a positive review, predict.
5. "Six models were compared on the same split. The linear models won on TF-IDF features,
   the tree models were behind" - open `Models/model_comparison.png`.
6. "The mistakes are sarcasm and mixed reviews, which bag-of-words cannot see" - open the
   error analysis section of the notebook.
