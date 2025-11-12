"""
Data collection module for soccer betting bot.
Supports multiple free APIs and web scraping fallbacks.
"""

import requests
import json
import time
import random
from datetime import datetime, timedelta
from pathlib import Path
import pandas as pd
from typing import Dict, List, Optional
import os
from dotenv import load_dotenv

load_dotenv()

class SoccerDataScraper:
    """Collects soccer match data from free APIs and web sources."""
    
    def __init__(self, data_dir: str = "data"):
        self.data_dir = Path(data_dir)
        self.raw_dir = self.data_dir / "raw_snapshots"
        self.processed_dir = self.data_dir / "processed"
        
        # Create directories
        self.raw_dir.mkdir(parents=True, exist_ok=True)
        self.processed_dir.mkdir(parents=True, exist_ok=True)
        
        # API configurations
        self.football_data_api_key = os.getenv("FOOTBALL_DATA_API_KEY", "")
        self.football_data_base = "https://api.football-data.org/v4"
        
        # Free alternative: API-Football (rapidapi) - requires free account
        self.api_football_key = os.getenv("API_FOOTBALL_KEY", "")
        self.api_football_base = "https://api-football-v1.p.rapidapi.com/v3"
        
        # User agents for scraping
        self.user_agents = [
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
            "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36",
            "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36"
        ]
    
    def _get_headers(self, api_type: str = "football_data") -> Dict:
        """Get headers for API requests."""
        if api_type == "football_data":
            headers = {
                "X-Auth-Token": self.football_data_api_key if self.football_data_api_key else "",
                "Accept": "application/json"
            }
        elif api_type == "api_football":
            headers = {
                "X-RapidAPI-Key": self.api_football_key if self.api_football_key else "",
                "X-RapidAPI-Host": "api-football-v1.p.rapidapi.com"
            }
        else:
            headers = {
                "User-Agent": random.choice(self.user_agents),
                "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8"
            }
        return headers
    
    def _delay(self, min_sec: float = 1.0, max_sec: float = 3.0):
        """Random delay to avoid rate limiting."""
        time.sleep(random.uniform(min_sec, max_sec))
    
    def fetch_football_data_matches(self, days_ahead: int = 7) -> Optional[Dict]:
        """Fetch matches from football-data.org API (free tier: 10 requests/min)."""
        if not self.football_data_api_key:
            print("⚠️  No API key for football-data.org. Using fallback methods.")
            return None
        
        try:
            # Get upcoming matches
            date_from = datetime.now().strftime("%Y-%m-%d")
            date_to = (datetime.now() + timedelta(days=days_ahead)).strftime("%Y-%m-%d")
            
            url = f"{self.football_data_base}/matches"
            params = {
                "dateFrom": date_from,
                "dateTo": date_to,
                "status": "SCHEDULED"
            }
            
            response = requests.get(url, headers=self._get_headers("football_data"), params=params, timeout=10)
            
            if response.status_code == 200:
                data = response.json()
                print(f"✅ Fetched {len(data.get('matches', []))} matches from football-data.org")
                return data
            else:
                print(f"⚠️  API error: {response.status_code}")
                return None
                
        except Exception as e:
            print(f"❌ Error fetching from football-data.org: {e}")
            return None
    
    def fetch_api_football_fixtures(self, days_ahead: int = 7) -> Optional[Dict]:
        """Fetch fixtures from API-Football (RapidAPI free tier)."""
        if not self.api_football_key:
            print("⚠️  No API key for API-Football. Skipping.")
            return None
        
        try:
            today = datetime.now()
            date_to = (today + timedelta(days=days_ahead)).strftime("%Y-%m-%d")
            
            url = f"{self.api_football_base}/fixtures"
            params = {
                "date": today.strftime("%Y-%m-%d"),
                "timezone": "UTC"
            }
            
            response = requests.get(url, headers=self._get_headers("api_football"), params=params, timeout=10)
            
            if response.status_code == 200:
                data = response.json()
                fixtures = data.get("response", [])
                print(f"✅ Fetched {len(fixtures)} fixtures from API-Football")
                return {"fixtures": fixtures}
            else:
                print(f"⚠️  API-Football error: {response.status_code}")
                return None
                
        except Exception as e:
            print(f"❌ Error fetching from API-Football: {e}")
            return None
    
    def scrape_odds_portal(self) -> Optional[List[Dict]]:
        """Fallback: Scrape odds from oddsportal.com (use with caution)."""
        try:
            from bs4 import BeautifulSoup
            
            # Example: This is a placeholder - actual implementation would need
            # to handle dynamic content and respect robots.txt
            print("⚠️  Web scraping fallback not fully implemented (requires careful handling)")
            return None
            
        except Exception as e:
            print(f"❌ Scraping error: {e}")
            return None
    
    def collect_daily_data(self) -> pd.DataFrame:
        """Main method to collect all available data sources."""
        all_matches = []
        
        # Try football-data.org first
        football_data = self.fetch_football_data_matches()
        if football_data:
            matches = self._parse_football_data(football_data)
            all_matches.extend(matches)
            self._delay()
        
        # Try API-Football
        api_football_data = self.fetch_api_football_fixtures()
        if api_football_data:
            matches = self._parse_api_football(api_football_data)
            all_matches.extend(matches)
            self._delay()
        
        # Save raw snapshot
        if all_matches:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            snapshot_path = self.raw_dir / f"snapshot_{timestamp}.json"
            with open(snapshot_path, "w") as f:
                json.dump(all_matches, f, indent=2)
            print(f"💾 Saved raw snapshot: {snapshot_path}")
        
        # Convert to DataFrame
        if all_matches:
            df = pd.DataFrame(all_matches)
            return df
        else:
            print("⚠️  No data collected. Using sample data for development.")
            return self._generate_sample_data()
    
    def _parse_football_data(self, data: Dict) -> List[Dict]:
        """Parse football-data.org API response."""
        matches = []
        for match in data.get("matches", []):
            home_team = match.get("homeTeam", {}).get("name", "")
            away_team = match.get("awayTeam", {}).get("name", "")
            match_date = match.get("utcDate", "")
            competition = match.get("competition", {}).get("name", "")
            
            # Extract odds if available
            odds = match.get("odds", {})
            
            matches.append({
                "match_id": match.get("id", ""),
                "home_team": home_team,
                "away_team": away_team,
                "match_date": match_date,
                "competition": competition,
                "status": match.get("status", "SCHEDULED"),
                "home_odds": odds.get("homeWin", None),
                "draw_odds": odds.get("draw", None),
                "away_odds": odds.get("awayWin", None),
                "source": "football-data.org"
            })
        
        return matches
    
    def _parse_api_football(self, data: Dict) -> List[Dict]:
        """Parse API-Football response."""
        matches = []
        for fixture in data.get("fixtures", []):
            home_team = fixture.get("teams", {}).get("home", {}).get("name", "")
            away_team = fixture.get("teams", {}).get("away", {}).get("name", "")
            match_date = fixture.get("fixture", {}).get("date", "")
            league = fixture.get("league", {}).get("name", "")
            
            # Extract odds if available
            bookmakers = fixture.get("bookmakers", [])
            home_odds = draw_odds = away_odds = None
            if bookmakers:
                odds_data = bookmakers[0].get("bets", [{}])[0].get("values", [])
                for odd in odds_data:
                    if odd.get("value") == "Home":
                        home_odds = odd.get("odd")
                    elif odd.get("value") == "Draw":
                        draw_odds = odd.get("odd")
                    elif odd.get("value") == "Away":
                        away_odds = odd.get("odd")
            
            matches.append({
                "match_id": fixture.get("fixture", {}).get("id", ""),
                "home_team": home_team,
                "away_team": away_team,
                "match_date": match_date,
                "competition": league,
                "status": fixture.get("fixture", {}).get("status", {}).get("short", "NS"),
                "home_odds": home_odds,
                "draw_odds": draw_odds,
                "away_odds": away_odds,
                "source": "api-football"
            })
        
        return matches
    
    def _generate_sample_data(self) -> pd.DataFrame:
        """Generate sample data for development/testing when APIs are unavailable."""
        import random
        
        teams = [
            "Manchester United", "Liverpool", "Arsenal", "Chelsea", "Manchester City",
            "Barcelona", "Real Madrid", "Atletico Madrid", "Bayern Munich", "Borussia Dortmund",
            "PSG", "Juventus", "AC Milan", "Inter Milan", "Napoli"
        ]
        
        matches = []
        for i in range(20):
            home = random.choice(teams)
            away = random.choice([t for t in teams if t != home])
            match_date = (datetime.now() + timedelta(days=random.randint(0, 7))).isoformat()
            
            # Generate realistic odds
            home_odds = round(random.uniform(1.5, 4.0), 2)
            draw_odds = round(random.uniform(2.5, 4.5), 2)
            away_odds = round(random.uniform(1.5, 4.0), 2)
            
            matches.append({
                "match_id": f"sample_{i}",
                "home_team": home,
                "away_team": away,
                "match_date": match_date,
                "competition": random.choice(["Premier League", "La Liga", "Bundesliga", "Serie A"]),
                "status": "SCHEDULED",
                "home_odds": home_odds,
                "draw_odds": draw_odds,
                "away_odds": away_odds,
                "source": "sample"
            })
        
        return pd.DataFrame(matches)


if __name__ == "__main__":
    scraper = SoccerDataScraper()
    df = scraper.collect_daily_data()
    print(f"\n📊 Collected {len(df)} matches")
    print(df.head())

