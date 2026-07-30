# E-Commerce Customer Analytics & Sales Forecasting

An end-to-end ML pipeline built on ~397,000 rows from a UK online retail dataset. I wanted to go beyond a single model and build something closer to what a real analytics stack looks like: segment customers, predict their future value, predict who's about to churn, and forecast overall revenue — then see where those pieces agree or contradict each other.

The most interesting finding wasn't a metric, it was a mismatch: the regression and the classifier both got dragged around by the same small group of wholesale buyers, which ended up being the actual insight (more on that below).

## 1. Customer segmentation (RFM + clustering)

Clustered ~4,300 unique customers using Recency, Frequency, and Monetary value into three usable groups:

- **Champions** — recent, frequent, high spend. Worth giving early access to new stock rather than discounts, since discounting people who'd buy anyway just eats margin.
- **Loyal customers** — steady repeat buyers, not flashy but they're the base the revenue sits on.
- **At risk / churned** — used to spend a lot, haven't bought in 90+ days.

## 2. Predicting future spend (linear regression)

Trained on 9 months of history to predict the next 3 months of spend per customer.

Recency came out with a coefficient of -0.34 — each day since a customer's last purchase costs about £0.34 off their predicted 90-day spend. Reasonable on its own, but the model's MAE was £980.59, which is rough. The wholesale buyers introduce enough variance that a linear model just isn't the right tool here — a tree-based or log-transformed approach would probably do better, and that's the next thing I'd try.

## 3. Churn prediction (random forest)

Separately, trained a Random Forest classifier to predict binary churn over the same 3-month window. ~64% accuracy — better than a coin flip, not great, which is about what I'd expect from retail data this noisy.

What's actually interesting is the feature importance: past spend (50.2%) mattered more than recency (37.9%). My read on this is that big spenders aren't necessarily "loyal" in the RFM sense — a lot of them are wholesale accounts that order once or twice a year in bulk, so a 90-day gap looks like churn to the model when it's really just their normal cycle. That's a labeling problem more than a modeling problem.

## 4. Revenue forecasting (ARIMA)

Aggregated to daily sales, smoothed with a 7-day rolling average, and fit an ARIMA(7,1,1) model. It picks up the weekly seasonality reasonably well and projects a roughly flat baseline over the next 30 days — no big swings expected if nothing changes on the business side.

## What I'd do differently next

The wholesale/retail mixing shows up in basically every model here, so the fix isn't a better regression or a better classifier — it's a clustering step *before* any of that, to split B2B from B2C and model them separately. I'd also want to swap the linear regression for something that handles the spend variance better (gradient boosting, or at least a log target), and build a simple day-60 win-back trigger off the recency decay number instead of leaving it as a static coefficient.

## Stack

- Python, Pandas, NumPy
- Scikit-learn (Linear Regression, Random Forest)
- Statsmodels (ARIMA)
- Matplotlib

## Running it

```bash
pip install pandas numpy scikit-learn statsmodels matplotlib openpyxl
```

Then open the notebook and run it top to bottom — it pulls the dataset from a URL, so there's no manual download step.

--
Sanjhuk Chakma
