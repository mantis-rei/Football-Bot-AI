"""
Prediction engine that loads trained models and generates betting recommendations.
Combines matches into 3+ odds tickets with high confidence.
"""

import pandas as pd
import numpy as np
import joblib
from pathlib import Path
from typing import List, Dict, Tuple, Optional
from itertools import combinations
import json
from datetime import datetime

class BettingPredictor:
    """Predicts match outcomes and generates betting combinations."""
    
    def __init__(self, model_dir: str = "models", data_dir: str = "data"):
        self.model_dir = Path(model_dir)
        self.data_dir = Path(data_dir)
        self.processed_dir = self.data_dir / "processed"
        
        # Load trained model
        self.model = self._load_model()
        self.scaler = self._load_scaler()
        self.feature_columns = self._load_feature_columns()
        
        # Confidence threshold
        self.confidence_threshold = 0.70
        
        # Minimum combined odds
        self.min_combined_odds = 3.0
    
    def _load_model(self):
        """Load the trained ML model."""
        model_files = list(self.model_dir.glob("*.joblib"))
        if not model_files:
            raise FileNotFoundError("No trained model found. Please run train_model.ipynb first.")
        
        # Load most recent model
        latest_model = max(model_files, key=lambda p: p.stat().st_mtime)
        print(f"📦 Loading model: {latest_model}")
        return joblib.load(latest_model)
    
    def _load_scaler(self):
        """Load the feature scaler."""
        scaler_file = self.model_dir / "scaler.joblib"
        if scaler_file.exists():
            print(f"📦 Loading scaler: {scaler_file}")
            return joblib.load(scaler_file)
        print("⚠️  No scaler found. Using raw features.")
        return None
    
    def _load_feature_columns(self) -> List[str]:
        """Load feature column names used during training."""
        columns_file = self.model_dir / "feature_columns.json"
        if columns_file.exists():
            with open(columns_file, "r") as f:
                return json.load(f)
        return []
    
    def predict_match(self, match_features: pd.Series) -> Dict[str, float]:
        """Predict outcome probabilities for a single match."""
        # Prepare features
        feature_vector = match_features[self.feature_columns].values.reshape(1, -1)
        
        # Scale features if scaler is available
        if self.scaler is not None:
            feature_vector = self.scaler.transform(feature_vector)
        
        # Get predictions
        if hasattr(self.model, "predict_proba"):
            probabilities = self.model.predict_proba(feature_vector)[0]
        else:
            # Fallback for models without predict_proba
            prediction = self.model.predict(feature_vector)[0]
            probabilities = np.array([0.33, 0.34, 0.33])  # Default equal probabilities
        
        # Map to outcomes
        outcome_map = {0: "home", 1: "draw", 2: "away"}
        predictions = {
            outcome_map.get(i, "unknown"): float(prob)
            for i, prob in enumerate(probabilities)
        }
        
        return predictions
    
    def predict_matches(self, matches_df: pd.DataFrame) -> pd.DataFrame:
        """Predict outcomes for all matches in dataframe."""
        predictions = []
        
        for idx, match in matches_df.iterrows():
            try:
                pred = self.predict_match(match)
                
                # Determine most likely outcome
                best_outcome = max(pred.items(), key=lambda x: x[1])
                confidence = best_outcome[1]
                
                predictions.append({
                    "match_id": match.get("match_id", idx),
                    "home_team": match.get("home_team_norm", match.get("home_team", "")),
                    "away_team": match.get("away_team_norm", match.get("away_team", "")),
                    "match_date": match.get("match_datetime", match.get("match_date", "")),
                    "competition": match.get("competition", ""),
                    "predicted_outcome": best_outcome[0],
                    "confidence": confidence,
                    "home_prob": pred.get("home", 0.0),
                    "draw_prob": pred.get("draw", 0.0),
                    "away_prob": pred.get("away", 0.0),
                    "home_odds": match.get("home_odds", None),
                    "draw_odds": match.get("draw_odds", None),
                    "away_odds": match.get("away_odds", None),
                    "recommended_odds": self._get_recommended_odds(match, best_outcome[0])
                })
            except Exception as e:
                print(f"⚠️  Error predicting match {idx}: {e}")
                continue
        
        return pd.DataFrame(predictions)
    
    def _get_recommended_odds(self, match: pd.Series, outcome: str) -> Optional[float]:
        """Get the odds for the recommended outcome."""
        odds_map = {
            "home": "home_odds",
            "draw": "draw_odds",
            "away": "away_odds"
        }
        odds_col = odds_map.get(outcome)
        return match.get(odds_col) if odds_col else None
    
    def filter_high_confidence(self, predictions_df: pd.DataFrame) -> pd.DataFrame:
        """Filter predictions that meet confidence threshold."""
        return predictions_df[predictions_df["confidence"] >= self.confidence_threshold].copy()
    
    def generate_combinations(self, predictions_df: pd.DataFrame, min_matches: int = 3, max_matches: int = 5) -> List[Dict]:
        """Generate betting combinations from high-confidence predictions."""
        high_conf = self.filter_high_confidence(predictions_df)
        
        if len(high_conf) < min_matches:
            print(f"⚠️  Only {len(high_conf)} high-confidence matches (need {min_matches})")
            return []
        
        # Limit to top N matches by confidence
        top_matches = high_conf.nlargest(max_matches, "confidence")
        
        combinations_list = []
        
        # Generate combinations of different sizes
        for combo_size in range(min_matches, min(len(top_matches), max_matches) + 1):
            for combo in combinations(top_matches.itertuples(), combo_size):
                combo_dict = self._create_combination(combo)
                if combo_dict["combined_odds"] >= self.min_combined_odds:
                    combinations_list.append(combo_dict)
        
        # Sort by combined confidence
        combinations_list.sort(key=lambda x: x["combined_confidence"], reverse=True)
        
        return combinations_list[:10]  # Return top 10 combinations
    
    def _create_combination(self, matches: Tuple) -> Dict:
        """Create a betting combination from a tuple of matches."""
        matches_list = []
        combined_odds = 1.0
        combined_confidence = 1.0
        
        for match in matches:
            outcome = match.predicted_outcome
            odds = match.recommended_odds
            confidence = match.confidence
            
            if odds and not np.isnan(odds):
                combined_odds *= odds
                combined_confidence *= confidence
                
                matches_list.append({
                    "match": f"{match.home_team} vs {match.away_team}",
                    "prediction": outcome.upper(),
                    "odds": float(odds),
                    "confidence": float(confidence),
                    "competition": match.competition,
                    "date": str(match.match_date)
                })
        
        return {
            "matches": matches_list,
            "combined_odds": float(combined_odds),
            "combined_confidence": float(combined_confidence),
            "num_matches": len(matches_list),
            "expected_value": combined_confidence * combined_odds - 1.0
        }
    
    def get_daily_predictions(self) -> Dict:
        """Get today's predictions and recommended betting combinations."""
        # Load latest processed data
        processed_files = list(self.processed_dir.glob("*.parquet"))
        if not processed_files:
            raise FileNotFoundError("No processed match data found. Run scraper and parser first.")
        
        latest_file = max(processed_files, key=lambda p: p.stat().st_mtime)
        matches_df = pd.read_parquet(latest_file)
        
        # Filter to upcoming matches only
        today = pd.Timestamp.now(tz="UTC")
        upcoming = matches_df[
            (matches_df["match_datetime"] > today) & 
            (matches_df["status"] == "SCHEDULED")
        ].copy()
        
        if len(upcoming) == 0:
            return {
                "status": "no_matches",
                "message": "No upcoming matches found",
                "predictions": [],
                "combinations": []
            }
        
        # Generate predictions
        predictions_df = self.predict_matches(upcoming)
        
        # Generate combinations
        combinations_list = self.generate_combinations(predictions_df)
        
        return {
            "status": "success",
            "timestamp": datetime.now().isoformat(),
            "total_matches": len(upcoming),
            "high_confidence_matches": len(self.filter_high_confidence(predictions_df)),
            "predictions": predictions_df.to_dict("records"),
            "recommended_combinations": combinations_list
        }
    
    def save_predictions(self, predictions: Dict, output_path: Optional[str] = None):
        """Save predictions to JSON file."""
        if output_path is None:
            output_path = self.data_dir / "predictions" / f"predictions_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
        
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(output_path, "w") as f:
            json.dump(predictions, f, indent=2, default=str)
        
        print(f"💾 Saved predictions: {output_path}")


if __name__ == "__main__":
    predictor = BettingPredictor()
    predictions = predictor.get_daily_predictions()
    
    print(f"\n📊 Predictions Summary:")
    print(f"Total matches: {predictions['total_matches']}")
    print(f"High confidence: {predictions['high_confidence_matches']}")
    print(f"Recommended combinations: {len(predictions['recommended_combinations'])}")
    
    if predictions['recommended_combinations']:
        print("\n🏆 Top Combination:")
        top = predictions['recommended_combinations'][0]
        print(f"Combined Odds: {top['combined_odds']:.2f}")
        print(f"Combined Confidence: {top['combined_confidence']:.2%}")
        for match in top['matches']:
            print(f"  - {match['match']}: {match['prediction']} (odds: {match['odds']:.2f}, conf: {match['confidence']:.2%})")

