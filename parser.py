"""
Data parsing and feature engineering module.
Processes raw match data and computes derived features for ML models.
"""

import pandas as pd
import numpy as np
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional
import json

class MatchDataParser:
    """Parses and enriches match data with features for ML prediction."""
    
    def __init__(self, data_dir: str = "data"):
        self.data_dir = Path(data_dir)
        self.raw_dir = self.data_dir / "raw_snapshots"
        self.processed_dir = self.data_dir / "processed"
        self.historical_dir = self.data_dir / "historical"
        
        # Create directories
        self.processed_dir.mkdir(parents=True, exist_ok=True)
        self.historical_dir.mkdir(parents=True, exist_ok=True)
        
        # Team name normalization mapping
        self.team_name_map = self._load_team_mapping()
    
    def _load_team_mapping(self) -> Dict[str, str]:
        """Load team name normalization mapping."""
        mapping_file = self.data_dir / "team_mapping.json"
        if mapping_file.exists():
            with open(mapping_file, "r") as f:
                return json.load(f)
        return {}
    
    def _save_team_mapping(self):
        """Save team name mapping."""
        mapping_file = self.data_dir / "team_mapping.json"
        with open(mapping_file, "w") as f:
            json.dump(self.team_name_map, f, indent=2)
    
    def normalize_team_names(self, df: pd.DataFrame) -> pd.DataFrame:
        """Normalize team names across different data sources."""
        df = df.copy()
        
        # Create normalized columns
        df["home_team_norm"] = df["home_team"].str.strip().str.title()
        df["away_team_norm"] = df["away_team"].str.strip().str.title()
        
        # Apply mapping if exists
        if self.team_name_map:
            df["home_team_norm"] = df["home_team_norm"].map(
                lambda x: self.team_name_map.get(x, x)
            )
            df["away_team_norm"] = df["away_team_norm"].map(
                lambda x: self.team_name_map.get(x, x)
            )
        
        return df
    
    def parse_timestamps(self, df: pd.DataFrame) -> pd.DataFrame:
        """Parse and normalize match timestamps."""
        df = df.copy()
        
        # Convert match_date to datetime
        df["match_datetime"] = pd.to_datetime(df["match_date"], errors="coerce", utc=True)
        df["match_date_parsed"] = df["match_datetime"].dt.date
        df["match_hour"] = df["match_datetime"].dt.hour
        df["match_day_of_week"] = df["match_datetime"].dt.dayofweek
        df["days_until_match"] = (df["match_datetime"] - pd.Timestamp.now(tz="UTC")).dt.days
        
        return df
    
    def compute_odds_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Compute features from betting odds."""
        df = df.copy()
        
        # Convert odds to implied probabilities
        for col in ["home_odds", "draw_odds", "away_odds"]:
            if col in df.columns:
                df[f"{col}_prob"] = 1 / df[col].replace([np.inf, -np.inf, 0], np.nan)
        
        # Total implied probability (should be > 1.0 due to bookmaker margin)
        prob_cols = [c for c in df.columns if c.endswith("_prob")]
        if prob_cols:
            df["total_implied_prob"] = df[prob_cols].sum(axis=1)
            df["bookmaker_margin"] = df["total_implied_prob"] - 1.0
        
        # Fair probabilities (normalized)
        if "home_odds_prob" in df.columns:
            df["fair_home_prob"] = df["home_odds_prob"] / df["total_implied_prob"]
            df["fair_draw_prob"] = df["draw_odds_prob"] / df["total_implied_prob"]
            df["fair_away_prob"] = df["away_odds_prob"] / df["total_implied_prob"]
        
        # Odds ratios
        if all(c in df.columns for c in ["home_odds", "away_odds"]):
            df["home_away_odds_ratio"] = df["home_odds"] / df["away_odds"]
            df["favorite_odds"] = df[["home_odds", "away_odds"]].min(axis=1)
            df["underdog_odds"] = df[["home_odds", "away_odds"]].max(axis=1)
        
        return df
    
    def compute_team_stats(self, df: pd.DataFrame, historical_df: Optional[pd.DataFrame] = None) -> pd.DataFrame:
        """Compute team statistics from historical data."""
        df = df.copy()
        
        if historical_df is None or len(historical_df) == 0:
            # Initialize default stats if no historical data
            for team_col in ["home_team_norm", "away_team_norm"]:
                df[f"{team_col}_elo"] = 1500.0  # Default ELO
                df[f"{team_col}_win_rate"] = 0.5
                df[f"{team_col}_form_points"] = 0.0
                df[f"{team_col}_goals_avg"] = 1.5
                df[f"{team_col}_goals_conceded_avg"] = 1.5
            return df
        
        # Compute ELO ratings (simplified)
        elo_ratings = self._compute_elo_ratings(historical_df)
        
        # Compute form metrics
        form_stats = self._compute_form_stats(historical_df)
        
        # Compute goal averages
        goal_stats = self._compute_goal_stats(historical_df)
        
        # Merge stats into main dataframe
        for team_col, prefix in [("home_team_norm", "home"), ("away_team_norm", "away")]:
            # ELO
            df[f"{prefix}_elo"] = df[team_col].map(elo_ratings).fillna(1500.0)
            
            # Form
            df[f"{prefix}_win_rate"] = df[team_col].map(form_stats.get("win_rate", {})).fillna(0.5)
            df[f"{prefix}_form_points"] = df[team_col].map(form_stats.get("form_points", {})).fillna(0.0)
            df[f"{prefix}_streak"] = df[team_col].map(form_stats.get("streak", {})).fillna(0)
            
            # Goals
            df[f"{prefix}_goals_avg"] = df[team_col].map(goal_stats.get("goals_avg", {})).fillna(1.5)
            df[f"{prefix}_goals_conceded_avg"] = df[team_col].map(goal_stats.get("goals_conceded_avg", {})).fillna(1.5)
        
        # Compute match-level features
        df["elo_diff"] = df["home_elo"] - df["away_elo"]
        df["form_diff"] = df["home_form_points"] - df["away_form_points"]
        df["expected_goals"] = df["home_goals_avg"] + df["away_goals_avg"]
        
        return df
    
    def _compute_elo_ratings(self, historical_df: pd.DataFrame, k_factor: int = 32) -> Dict[str, float]:
        """Compute ELO ratings from historical matches."""
        elo = {}
        
        # Initialize all teams at 1500
        all_teams = set(historical_df["home_team_norm"].dropna()) | set(historical_df["away_team_norm"].dropna())
        for team in all_teams:
            elo[team] = 1500.0
        
        # Process historical matches (if results available)
        if "result" in historical_df.columns:
            for _, match in historical_df.iterrows():
                home = match["home_team_norm"]
                away = match["away_team_norm"]
                result = match["result"]  # 'H', 'D', 'A'
                
                # Expected scores
                home_expected = 1 / (1 + 10 ** ((elo.get(away, 1500) - elo.get(home, 1500)) / 400))
                away_expected = 1 - home_expected
                
                # Actual scores
                if result == "H":
                    home_actual, away_actual = 1.0, 0.0
                elif result == "A":
                    home_actual, away_actual = 0.0, 1.0
                else:
                    home_actual, away_actual = 0.5, 0.5
                
                # Update ELO
                elo[home] = elo.get(home, 1500) + k_factor * (home_actual - home_expected)
                elo[away] = elo.get(away, 1500) + k_factor * (away_actual - away_expected)
        
        return elo
    
    def _compute_form_stats(self, historical_df: pd.DataFrame, matches: int = 5) -> Dict[str, Dict]:
        """Compute recent form statistics for each team."""
        stats = {}
        
        if "result" not in historical_df.columns or len(historical_df) == 0:
            return {"win_rate": {}, "form_points": {}, "streak": {}}
        
        all_teams = set(historical_df["home_team_norm"].dropna()) | set(historical_df["away_team_norm"].dropna())
        
        for team in all_teams:
            # Get recent matches for this team
            team_matches = historical_df[
                (historical_df["home_team_norm"] == team) | (historical_df["away_team_norm"] == team)
            ].sort_values("match_datetime", ascending=False).head(matches)
            
            if len(team_matches) == 0:
                continue
            
            # Compute results
            results = []
            for _, match in team_matches.iterrows():
                if match["home_team_norm"] == team:
                    results.append(match.get("result", "D"))
                else:
                    # Reverse result for away team
                    result = match.get("result", "D")
                    if result == "H":
                        results.append("A")
                    elif result == "A":
                        results.append("H")
                    else:
                        results.append("D")
            
            # Win rate
            wins = sum(1 for r in results if r == "H")
            win_rate = wins / len(results) if results else 0.5
            
            # Form points (3 for win, 1 for draw, 0 for loss)
            form_points = sum(3 if r == "H" else 1 if r == "D" else 0 for r in results) / len(results) if results else 0.0
            
            # Current streak
            streak = 0
            if results:
                first_result = results[0]
                for r in results:
                    if r == first_result:
                        streak += 1 if first_result == "H" else -1 if first_result == "A" else 0
                    else:
                        break
            
            stats[team] = {
                "win_rate": win_rate,
                "form_points": form_points,
                "streak": streak
            }
        
        return {
            "win_rate": {k: v["win_rate"] for k, v in stats.items()},
            "form_points": {k: v["form_points"] for k, v in stats.items()},
            "streak": {k: v["streak"] for k, v in stats.items()}
        }
    
    def _compute_goal_stats(self, historical_df: pd.DataFrame) -> Dict[str, Dict]:
        """Compute goal statistics for each team."""
        stats = {}
        
        if "home_goals" not in historical_df.columns or len(historical_df) == 0:
            return {"goals_avg": {}, "goals_conceded_avg": {}}
        
        all_teams = set(historical_df["home_team_norm"].dropna()) | set(historical_df["away_team_norm"].dropna())
        
        for team in all_teams:
            # Home matches
            home_matches = historical_df[historical_df["home_team_norm"] == team]
            away_matches = historical_df[historical_df["away_team_norm"] == team]
            
            home_goals = home_matches["home_goals"].sum() if len(home_matches) > 0 else 0
            home_conceded = home_matches["away_goals"].sum() if len(home_matches) > 0 else 0
            away_goals = away_matches["away_goals"].sum() if len(away_matches) > 0 else 0
            away_conceded = away_matches["home_goals"].sum() if len(away_matches) > 0 else 0
            
            total_matches = len(home_matches) + len(away_matches)
            if total_matches > 0:
                goals_avg = (home_goals + away_goals) / total_matches
                goals_conceded_avg = (home_conceded + away_conceded) / total_matches
            else:
                goals_avg = 1.5
                goals_conceded_avg = 1.5
            
            stats[team] = {
                "goals_avg": goals_avg,
                "goals_conceded_avg": goals_conceded_avg
            }
        
        return {
            "goals_avg": {k: v["goals_avg"] for k, v in stats.items()},
            "goals_conceded_avg": {k: v["goals_conceded_avg"] for k, v in stats.items()}
        }
    
    def compute_league_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Compute league/competition-level features."""
        df = df.copy()
        
        # League difficulty (simplified - could be enhanced with actual rankings)
        league_tiers = {
            "Premier League": 1.0,
            "La Liga": 1.0,
            "Bundesliga": 1.0,
            "Serie A": 1.0,
            "Ligue 1": 0.9,
            "Champions League": 1.2,
            "Europa League": 0.8
        }
        
        df["league_tier"] = df["competition"].map(
            lambda x: league_tiers.get(x, 0.7)
        )
        
        return df
    
    def process_matches(self, df: pd.DataFrame, historical_df: Optional[pd.DataFrame] = None) -> pd.DataFrame:
        """Main processing pipeline."""
        print("🔄 Processing match data...")
        
        # Step 1: Normalize team names
        df = self.normalize_team_names(df)
        
        # Step 2: Parse timestamps
        df = self.parse_timestamps(df)
        
        # Step 3: Compute odds features
        df = self.compute_odds_features(df)
        
        # Step 4: Compute team statistics
        df = self.compute_team_stats(df, historical_df)
        
        # Step 5: Compute league features
        df = self.compute_league_features(df)
        
        # Save processed data
        timestamp = datetime.now().strftime("%Y%m%d")
        output_path = self.processed_dir / f"processed_{timestamp}.parquet"
        df.to_parquet(output_path, index=False)
        print(f"💾 Saved processed data: {output_path}")
        
        return df
    
    def load_historical_data(self) -> Optional[pd.DataFrame]:
        """Load historical match data for training."""
        historical_files = list(self.historical_dir.glob("*.parquet"))
        if not historical_files:
            return None
        
        dfs = []
        for file in historical_files:
            try:
                df = pd.read_parquet(file)
                dfs.append(df)
            except Exception as e:
                print(f"⚠️  Error loading {file}: {e}")
        
        if dfs:
            return pd.concat(dfs, ignore_index=True)
        return None


if __name__ == "__main__":
    parser = MatchDataParser()
    
    # Load sample data
    from scraper import SoccerDataScraper
    scraper = SoccerDataScraper()
    raw_df = scraper.collect_daily_data()
    
    # Process it
    processed_df = parser.process_matches(raw_df)
    print(f"\n✅ Processed {len(processed_df)} matches with {len(processed_df.columns)} features")
    print(processed_df.head())

