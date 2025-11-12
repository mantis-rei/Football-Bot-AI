# 🚀 Quick Start Guide

Get the AI Soccer Betting Bot up and running in 5 minutes!

## Step 1: Install Dependencies

```bash
pip install -r requirements.txt
playwright install chromium
```

## Step 2: Setup Project

```bash
python setup.py
```

This creates all necessary directories and checks dependencies.

## Step 3: Configure API Keys (Optional)

Create a `.env` file:

```env
FOOTBALL_DATA_API_KEY=your_key_here
API_FOOTBALL_KEY=your_key_here
```

**Note**: If you don't have API keys, the system will use sample data automatically.

## Step 4: Collect Data

```bash
python scraper.py
```

This fetches today's matches from available APIs or generates sample data.

## Step 5: Process Data

```bash
python parser.py
```

This enriches the data with features (ELO, form, odds analysis).

## Step 6: Train Model

Open `train_model.ipynb` in Jupyter and run all cells:

```bash
jupyter notebook train_model.ipynb
```

Or execute directly:

```bash
jupyter nbconvert --to notebook --execute train_model.ipynb
```

## Step 7: Generate Predictions

```bash
python predictor.py
```

## Step 8: Launch Web Interface

```bash
streamlit run app.py
```

Open your browser to `http://localhost:8501` to see predictions!

## 🎯 Full Workflow Example

```bash
# 1. Setup
python setup.py

# 2. Collect & Process
python scraper.py
python parser.py

# 3. Train (first time only, or when retraining)
jupyter notebook train_model.ipynb

# 4. Predict & View
python predictor.py
streamlit run app.py
```

## 🔄 Daily Updates

The system can run automatically via GitHub Actions (see `.github/workflows/daily_scrape.yml`).

Or run manually:

```bash
python scraper.py && python parser.py && python predictor.py
```

## ❓ Troubleshooting

### "No trained model found"
- Run `train_model.ipynb` first to train a model

### "No matches found"
- Check your API keys in `.env`
- System will use sample data if APIs unavailable

### "Module not found"
- Run `pip install -r requirements.txt`

## 📚 Next Steps

- Collect historical match results in `data/historical/` for better model performance
- Adjust confidence thresholds in the web interface
- Review predictions and track performance over time

---

**Happy Betting! ⚽** (Remember: This is for educational purposes only)

