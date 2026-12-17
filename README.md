#  Telecom Customer Churn Predictor

A Streamlit app that looks at a telecom customer's usage and account details and predicts whether they're likely to **stay** or **leave**. It also shows how confident the model is.

This was my way of learning how to handle an imbalanced classification problem and then turn the result into something you can actually click through.

## What it does

You enter things like:

- Whether the customer has raised a complaint
- Failed calls, total calls and total call minutes
- SMS count and number of unique contacts called
- Subscription length (months)
- Monthly recharge / bill (₹)
- Plan type (prepaid or postpaid) and SIM status

You get:

- A verdict: **High Risk (Will Churn)** or **Safe (Will Stay)**
- The churn probability, or the retention confidence if the customer is predicted to stay

## How it works

The data is the UCI **Iranian Churn** dataset (3,150 customers). Most customers in it do not churn, so a model trained on the raw data would learn to say "stays" almost every time. To deal with that, `model.py`:

1. Removes duplicate rows
2. Keeps all the churners and randomly samples 450 non-churners, giving a roughly balanced set
3. Runs 5-fold cross-validation on a baseline Random Forest and prints the F1 score
4. Splits the data 80/20 (stratified) and runs `GridSearchCV` over the number of trees, max depth and min samples split, optimising for F1
5. Prints a classification report on the held-out test set
6. Saves the best model and default values to `churn_model.pkl`

## Running it

You need Python 3.9 or newer.

```bash
pip install -r requirements.txt
python model.py
streamlit run app.py
```

Run `model.py` first, or the app will tell you the model file is missing. The grid search can take a little while, and the first run needs internet to download the dataset.

## Files

```
churn/
├── app.py            # Streamlit interface
├── model.py          # trains the model and saves churn_model.pkl
├── requirements.txt
└── README.md
```

`requirements.txt`:

```
streamlit
pandas
numpy
scikit-learn
joblib
ucimlrepo
```

## Things to be aware of

- **Some form inputs are approximations.** The app converts your monthly bill into the dataset's "charge amount" scale (0 to 10) with a simple formula, and minutes are converted to seconds because the dataset uses seconds.
- **"Customer Value" is made up.** The app calculates it with my own formula from minutes, SMS and bill. It isn't the original definition from the dataset, so it may nudge predictions in odd ways.
- **Age and age group are not on the form.** The app fills them with dataset medians.
- **Downsampling throws data away.** It keeps the classes balanced, but the model sees fewer non-churn examples than exist.
- The data comes from Iran, so the usage patterns may not match Indian telecom customers. The ₹ amounts are for display only.

## Ideas for later

- Try class weights or SMOTE instead of downsampling
- Compare with gradient boosting models
- Show which features pushed a prediction towards churn or stay
- Add a batch mode where you upload a CSV of customers

## Built with

Python, Streamlit, pandas, NumPy, scikit-learn, joblib, ucimlrepo

## Data

[UCI Iranian Churn dataset](https://archive.ics.uci.edu/dataset/563/iranian+churn+dataset)
