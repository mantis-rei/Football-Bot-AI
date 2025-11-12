# ⚽ AI Soccer Betting Bot

An end-to-end AI/ML system that predicts reliable daily soccer bets with 3+ combined odds using web scraping and free football APIs. The system automatically collects, processes, and analyzes data, then outputs confident match predictions with probabilities.

## 🎯 Features

- **Automated Data Collection**: Scrapes match data from free APIs (football-data.org, API-Football) with fallback to web scraping
- **Advanced Feature Engineering**: Computes ELO ratings, form metrics, odds-implied probabilities, and team statistics
- **Machine Learning Predictions**: Uses XGBoost, LightGBM, and scikit-learn models to predict match outcomes
- **Smart Betting Combinations**: Generates 3+ odds combinations with high confidence (≥70%)
- **Web Interface**: Streamlit-based UI for viewing predictions and statistics
- **Automated Daily Updates**: GitHub Actions workflow for daily data collection and model retraining

## 📋 Requirements

- Python 3.8+
- Free API keys (optional but recommended):
  - [football-data.org](https://www.football-data.org/) - Free tier: 10 requests/min
  - [API-Football (RapidAPI)](https://rapidapi.com/api-sports/api/api-football) - Free tier available

## 🚀 Quick Start

### 1. Installation

```bash
# Clone the repository
git clone <your-repo-url>
cd predBot

# Install dependencies
pip install -r requirements.txt

# Install Playwright browsers (for web scraping)
playwright install chromium
```

### 2. Configuration

Create a `.env` file in the root directory:

```env
FOOTBALL_DATA_API_KEY=your_football_data_api_key_here
API_FOOTBALL_KEY=your_api_football_key_here
```

**Note**: If you don't have API keys, the system will use sample data for development.

### 3. Data Collection

```bash
# Collect today's match data
python scraper.py
```

This will:
- Fetch matches from available APIs
- Save raw snapshots to `data/raw_snapshots/`
- Generate sample data if APIs are unavailable

### 4. Data Processing

```bash
# Process and enrich match data
python parser.py
```

This will:
- Normalize team names
- Compute features (ELO, form, odds probabilities)
- Save processed data to `data/processed/`

### 5. Model Training

Open and run `train_model.ipynb` in Jupyter:

```bash
jupyter notebook train_model.ipynb
```

Or convert and run:

```bash
jupyter nbconvert --to notebook --execute train_model.ipynb
```

This will:
- Train multiple ML models (Random Forest, XGBoost, LightGBM, Gradient Boosting)
- Select the best performing model
- Save model to `models/` directory

### 6. Generate Predictions

```bash
# Generate daily predictions
python predictor.py
```

### 7. Launch Web Interface

```bash
streamlit run app.py
```

The web interface will open in your browser, showing:
- 🏆 Recommended betting combinations
- 📊 All match predictions
- 📈 Performance statistics

## 📁 Project Structure

```
predBot/
├── scraper.py              # Data collection from APIs/web scraping
├── parser.py               # Data processing and feature engineering
├── predictor.py            # ML prediction engine and betting combinations
├── app.py                  # Streamlit web interface
├── train_model.ipynb       # Jupyter notebook for model training
├── requirements.txt        # Python dependencies
├── .env                    # API keys (create this)
├── .github/
│   └── workflows/
│       └── daily_scrape.yml  # Automated daily collection
├── data/
│   ├── raw_snapshots/      # Raw API responses
│   ├── processed/          # Processed match data
│   ├── historical/         # Historical matches for training
│   └── predictions/        # Generated predictions
└── models/
    ├── betting_model_*.joblib  # Trained ML models
    ├── scaler.joblib       # Feature scaler
    └── feature_columns.json    # Feature metadata
```

## 🔧 Usage

### Manual Workflow

1. **Collect Data**: `python scraper.py`
2. **Process Data**: `python parser.py`
3. **Train Model**: Run `train_model.ipynb` (only needed initially or when retraining)
4. **Generate Predictions**: `python predictor.py`
5. **View Results**: `streamlit run app.py`

### Automated Workflow (GitHub Actions)

The `.github/workflows/daily_scrape.yml` workflow automatically:
- Runs daily at 6 AM UTC
- Collects new match data
- Processes and stores data
- Retrains models (if historical data available)
- Generates predictions
- Commits updates to repository

**Setup GitHub Secrets**:
1. Go to repository Settings → Secrets and variables → Actions
2. Add secrets:
   - `FOOTBALL_DATA_API_KEY`
   - `API_FOOTBALL_KEY`

## 🎓 How It Works

### 1. Data Collection
- Fetches upcoming matches from free football APIs
- Extracts odds, team information, and match schedules
- Falls back to sample data if APIs unavailable

### 2. Feature Engineering
- **ELO Ratings**: Team strength based on historical performance
- **Form Metrics**: Recent win/loss streaks and form points
- **Odds Analysis**: Implied probabilities and bookmaker margins
- **Team Statistics**: Goal averages, win rates, home/away performance
- **League Features**: Competition difficulty tiers

### 3. Machine Learning
- Trains multiple models (XGBoost, LightGBM, Random Forest, Gradient Boosting)
- Uses time-series cross-validation to prevent data leakage
- Selects best model based on accuracy and calibration
- Predicts probabilities for Home/Draw/Away outcomes

### 4. Betting Combinations
- Filters predictions with confidence ≥70%
- Generates combinations of 3-5 matches
- Ensures combined odds ≥3.0x
- Ranks by combined confidence and expected value

## 📊 Model Performance

The system evaluates models using:
- **Accuracy**: Overall prediction accuracy
- **Classification Report**: Precision, recall, F1-score per outcome
- **Confusion Matrix**: Detailed prediction breakdown

Best model is automatically selected and saved.

## ⚠️ Important Notes

1. **Free Tier Limits**: Respect API rate limits (football-data.org: 10 req/min)
2. **Sample Data**: System works with sample data if APIs unavailable
3. **Historical Data**: For best results, collect historical match results in `data/historical/`
4. **Model Retraining**: Retrain periodically as new data becomes available
5. **Legal Disclaimer**: This is for educational purposes. Betting involves risk.

## 🛠️ Troubleshooting

### No API Keys
- System will use sample data automatically
- You can still test the full pipeline

### Model Not Found
- Run `train_model.ipynb` first to train a model
- Check that `models/` directory contains `.joblib` files

### No Predictions Generated
- Ensure you've collected data (`scraper.py`)
- Processed data (`parser.py`)
- Trained a model (`train_model.ipynb`)

### API Rate Limits
- System includes random delays between requests
- If hitting limits, reduce frequency or upgrade API tier

## 📝 License

This project is for educational purposes. Use at your own risk.

## 🤝 Contributing

Contributions welcome! Areas for improvement:
- Additional data sources
- Enhanced feature engineering
- Model improvements
- Performance tracking
- UI enhancements

## 📧 Support

For issues or questions, please open an issue on GitHub.

---

**Built with ❤️ using Python, scikit-learn, XGBoost, and Streamlit**

