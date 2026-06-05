# 🏠 House Price Predictor

## What is this?

Imagine you want to buy a toy at a store, but you don't know how much it costs. You look at other toys — big ones cost more, small ones cost less, fancy ones cost more. After looking at enough toys, you get pretty good at guessing the price of a new toy just by looking at it.

This project does the exact same thing — but with houses. I showed a computer **20,640 real houses** in California, told it things like how big they are, where they are, and how many people live nearby — and the computer learned to **guess the price** of any house it hasn't seen before.

That's machine learning. The computer doesn't get told the rules. It figures them out itself just by looking at enough examples.

---

## What does it actually do?

- Loads a real dataset of California houses
- Trains two different AI models to predict house prices
- Compares which model is more accurate
- Shows two charts: one comparing predicted vs actual prices, one showing which factors matter most

---

## What I built it with

| Tool | What it's for |
|---|---|
| Python | The programming language everything is written in |
| pandas | Loading and handling the data like a spreadsheet |
| scikit-learn | The machine learning library — trains the models |
| matplotlib | Drawing the charts |
| seaborn | Making the charts look nicer |

---

## How I built it — step by step

**Step 1 — Got the data**

I used a built-in dataset called the California Housing Dataset. It has info on 20,640 neighbourhoods across California from the 1990 census. Each row has things like average income, house age, number of rooms, and the target we're trying to predict: median house value.

**Step 2 — Split the data**

You can't test yourself with the same questions you studied. So I split the data: 80% goes to *training* (the computer learns from this), and 20% goes to *testing* (we check how good it got without it having seen those before).

**Step 3 — Trained two models**

I trained two different models and compared them:

- **Linear Regression** — the simpler one. It draws a straight line through the data and uses that to make predictions. Fast, but not very flexible.
- **Random Forest** — the smarter one. It builds 100 different decision trees, each making their own guess, then takes the average. Much more accurate.

**Step 4 — Measured accuracy**

I used two metrics:
- **MAE (Mean Absolute Error)** — on average, how many dollars off is the prediction?
- **R² score** — how much of the variation in price does the model actually explain? Closer to 1.0 is better.

Random Forest beat Linear Regression on both.

**Step 5 — Made charts**

Chart 1 — Actual vs Predicted: plots every house in the test set. If the model were perfect, every dot would sit on the red diagonal line. The closer to the line, the better.

Chart 2 — Feature Importance: shows which factors the model relied on most. Turns out median income is by far the strongest predictor of house price.

---

## Results

| Model | MAE | R² |
|---|---|---|
| Linear Regression | ~0.53 | ~0.60 |
| Random Forest | ~0.33 | ~0.81 |

The Random Forest model explains **81% of the variation** in house prices just from 8 simple features. Not bad.

---

## What I learned

- How to load and explore a real dataset
- The difference between simple and ensemble models
- How to evaluate a model properly (not just run it and hope)
- How to visualise results so they actually mean something
- That where a house is and how rich the neighbourhood is matters more than almost anything else

---

*Built by Alexander Davidov*
