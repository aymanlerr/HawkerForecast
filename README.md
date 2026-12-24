# Hawker Forecast

Forecasts daily dish sales for a Singapore hawker stall, so the owner knows how much to prepare tomorrow, and explains the forecast in plain language.

> Work in progress.

## Plan

1. **Data:** a simulator for one stall (weekday and weekend patterns, rain, school and public holidays, paydays) plus historical Singapore weather from data.gov.sg.
2. **Model:** a "same day last week" baseline, then LightGBM with time-based splits, compared on MAE / MAPE.
3. **Pipeline:** a nightly GitHub Actions job fetches the weather forecast, predicts, and writes `forecasts.json`.
4. **Dashboard:** a static page on GitHub Pages with tomorrow's prep list and a 7-day chart.
5. **Summaries:** a short daily summary in English, Malay and Chinese from a small local LLM.

Runs at $0: no servers, only free tools.

## Layout

```
notebooks/          experiments and learning
data/               simulated and weather data (large files not committed)
src/                simulator, features and model code
site/               dashboard for GitHub Pages
.github/workflows/  nightly forecast job
```

## Setup

```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
jupyter notebook
```
