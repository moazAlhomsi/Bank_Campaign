# Bank campaign

Who is worth calling? A term-deposit campaign from a Portuguese retail bank, 45,211 contacts,
scored by logistic regression and a small multilayer perceptron.

The positive class is about 11% of the data. The app lets you move the decision threshold and
watch precision and recall trade places, because that choice belongs to the campaign, not to the
model.

## Run locally

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

## Data note

`duration` is the length of the call and is only known after the call ends. The saved models
were trained with it, so the AUC is optimistic for a pre-call ranking task. The app states this
rather than hiding the feature.

Live app: https://bank-campaign-app.herokuapp.com/

## Stack

- Python 3.12, Streamlit 1.68, scikit-learn 1.7.2
- Heroku stack `heroku-26`, builder `heroku/builder:26`
- `plot_roc_curve` was removed from scikit-learn 1.2; the app uses `RocCurveDisplay`.
