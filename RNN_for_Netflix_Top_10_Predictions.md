# RNN for Netflix Top 10 Predictions

[Open the notebook in Google Colab](https://colab.research.google.com/github/DilanRathnayake521/RNN-for-Predictions/blob/main/netflix-country-entry-gru.ipynb)

This project uses a gated recurrent unit (GRU) to forecast where a film or TV season will chart next. Given a title that has just made its first observed appearance on any tracked Netflix Top 10 chart, the model estimates its chance of entering each remaining market's Top 10 in **either of the next two weeks**.

## Example forecast

The Indonesian action film *Never Surrender* charted in 83 of the 93 tracked markets in the week ending November 15, 2026. The model scored the other 10 markets for the weeks ending November 22 and November 29. These were its three highest estimates in a three-epoch CPU run.

| Country | Estimated chance of charting in either week |
| --- | ---: |
| Iceland | 38.2% |
| Australia | 34.2% |
| Latvia | 32.2% |

The Iceland score means the model estimated a 38.2% chance that the film would appear at any rank from #1 to #10 on Iceland's Netflix Films chart in at least one of those weeks.

## Run in Google Colab

1. Open [`netflix-country-entry-gru.ipynb`](netflix-country-entry-gru.ipynb) in Colab. Choose **Runtime → Run all** to train the models and produce the results. Set `QUICK_MODE = True` in the first code cell for a shorter run. To use a GPU, select one under **Runtime → Change runtime type** and keep `USE_GPU = True`. The GRU also runs on a CPU. [Google Colab FAQ](https://research.google.com/colaboratory/faq.html)
2. If the automatic download fails, get the TSV from **Downloads → Lists → Country Lists** on the Netflix Top 10 page. Set `UPLOAD_COUNTRY_TSV = True` in the first code cell, rerun the notebook, and select the file when prompted. You can also specify an existing file with `COUNTRY_TSV`. [Netflix Tudum Top 10](https://www.netflix.com/tudum/top10)
3. To forecast a different film or TV season, set `TITLE_QUERY` in the last code cell and rerun that cell. Enter part of a title that first charted in your loaded archive's latest week. The output names the title, gives both forecast dates, and ranks the eligible markets by their estimated probabilities.

## Data and model

The notebook uses Netflix's public weekly country charts for films and TV seasons. The November 15, 2026 archive used in the example contained 523,360 chart rows. The model's panel includes 93 markets with complete charts during the period used to prepare training data. The target is the first observed appearance of a title in a market's Top 10. [Netflix weekly country chart archive](https://www.netflix.com/tudum/top10/data/all-weeks-countries.tsv)

- **Debut information** includes the title's first-week ranks, the share of tracked markets it reached, and whether it is a film or TV season.
- **Historical information** comes from eight earlier groups of titles of the same type that shared at least one debut market. For each week, the model counts comparable titles that started off the destination's chart, counts how many entered it within two weeks, and uses the entry rate and chart turnover. Each historical outcome was available by the forecast date.
- **The GRU** reads the eight weekly inputs in order. A prediction layer combines the GRU's final state with the debut information and a learned representation of the destination market. A sigmoid converts the result to a probability. The notebook also fits logistic regression and boosted trees as baselines.

## Evaluation

The models train on forecasts from July 2023 through 2024. The GRU selects its best epoch using 2025 validation data. The held-out test uses 2026 forecasts with outcomes through November 15. Each forecast's two outcome weeks stay within its assigned split.

The verified three-epoch CPU run scored the GRU on **179,417 held-out title–market pairs**. Of those pairs, **4,550 (2.54%)** had an observed Top 10 entry.

| Metric | GRU result |
| --- | ---: |
| Average precision | 0.1837 |
| Mean precision among the top five markets per title | 6.52% |
| Brier score | 0.02258 |

The notebook calculates these metrics for all three models and plots their precision–recall curves. The table above reports the verified CPU GRU run.

## Notebook and math guide

- [`netflix-country-entry-gru.ipynb`](netflix-country-entry-gru.ipynb) contains the full workflow and equations directly above each code cell, with worked examples for feature construction, GRU training, and forecast probabilities.
- [`netflix-notebook-cell-guide.txt`](netflix-notebook-cell-guide.txt) is the companion math guide in plain text. Its LaTeX equations render as formatted math in the notebook.
