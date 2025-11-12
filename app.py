"""
Streamlit web application for viewing betting predictions.
"""

import streamlit as st
import pandas as pd
from datetime import datetime
from pathlib import Path
import json
from predictor import BettingPredictor

# Page configuration
st.set_page_config(
    page_title="AI Betting Bot",
    page_icon="⚽",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
    <style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .prediction-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        margin: 0.5rem 0;
    }
    .high-confidence {
        color: #28a745;
        font-weight: bold;
    }
    .medium-confidence {
        color: #ffc107;
        font-weight: bold;
    }
    .low-confidence {
        color: #dc3545;
    }
    </style>
""", unsafe_allow_html=True)

@st.cache_resource
def load_predictor():
    """Load predictor with caching."""
    try:
        return BettingPredictor()
    except Exception as e:
        st.error(f"Error loading predictor: {e}")
        return None

def format_confidence(conf: float) -> str:
    """Format confidence with color coding."""
    if conf >= 0.70:
        return f'<span class="high-confidence">{conf:.1%}</span>'
    elif conf >= 0.50:
        return f'<span class="medium-confidence">{conf:.1%}</span>'
    else:
        return f'<span class="low-confidence">{conf:.1%}</span>'

def main():
    st.markdown('<div class="main-header">⚽ AI Soccer Betting Bot</div>', unsafe_allow_html=True)
    
    # Sidebar
    with st.sidebar:
        st.header("⚙️ Settings")
        confidence_threshold = st.slider(
            "Confidence Threshold",
            min_value=0.50,
            max_value=0.95,
            value=0.70,
            step=0.05
        )
        min_odds = st.slider(
            "Minimum Combined Odds",
            min_value=2.0,
            max_value=10.0,
            value=3.0,
            step=0.5
        )
        
        st.header("ℹ️ About")
        st.info("""
        This AI betting bot uses machine learning to predict soccer match outcomes.
        
        **Features:**
        - Daily match predictions
        - High-confidence betting combinations
        - Real-time odds analysis
        - Historical performance tracking
        """)
    
    # Load predictor
    predictor = load_predictor()
    if predictor is None:
        st.error("⚠️ Could not load prediction model. Please ensure the model is trained first.")
        st.info("Run `train_model.ipynb` to train the model.")
        return
    
    # Update thresholds
    predictor.confidence_threshold = confidence_threshold
    predictor.min_combined_odds = min_odds
    
    # Main content
    tab1, tab2, tab3 = st.tabs(["🏆 Recommended Bets", "📊 All Predictions", "📈 Statistics"])
    
    with tab1:
        st.header("🎯 Top Betting Combinations")
        
        if st.button("🔄 Refresh Predictions", type="primary"):
            st.cache_resource.clear()
            predictor = load_predictor()
        
        try:
            predictions = predictor.get_daily_predictions()
            
            if predictions["status"] == "no_matches":
                st.warning("No upcoming matches found. Check back later!")
                return
            
            # Display summary
            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("Total Matches", predictions["total_matches"])
            with col2:
                st.metric("High Confidence", predictions["high_confidence_matches"])
            with col3:
                st.metric("Combinations", len(predictions["recommended_combinations"]))
            
            # Display combinations
            if predictions["recommended_combinations"]:
                for idx, combo in enumerate(predictions["recommended_combinations"][:5], 1):
                    with st.expander(
                        f"🎲 Combination #{idx} | Odds: {combo['combined_odds']:.2f}x | "
                        f"Confidence: {combo['combined_confidence']:.1%}",
                        expanded=(idx == 1)
                    ):
                        col1, col2 = st.columns(2)
                        with col1:
                            st.metric("Combined Odds", f"{combo['combined_odds']:.2f}x")
                            st.metric("Expected Value", f"{combo['expected_value']:.2%}")
                        with col2:
                            st.metric("Combined Confidence", f"{combo['combined_confidence']:.1%}")
                            st.metric("Number of Matches", combo['num_matches'])
                        
                        st.subheader("Matches in this combination:")
                        for match in combo['matches']:
                            st.markdown(f"""
                            **{match['match']}** ({match['competition']})
                            - Prediction: **{match['prediction']}**
                            - Odds: {match['odds']:.2f}x
                            - Confidence: {format_confidence(match['confidence'])}
                            - Date: {match['date']}
                            """, unsafe_allow_html=True)
            else:
                st.warning("No high-confidence combinations found. Try lowering the confidence threshold.")
                
        except Exception as e:
            st.error(f"Error generating predictions: {e}")
            st.info("Make sure you have:")
            st.info("1. Collected data using `scraper.py`")
            st.info("2. Processed data using `parser.py`")
            st.info("3. Trained a model using `train_model.ipynb`")
    
    with tab2:
        st.header("📊 All Match Predictions")
        
        try:
            predictions = predictor.get_daily_predictions()
            
            if predictions["status"] == "no_matches":
                st.warning("No upcoming matches found.")
                return
            
            # Create DataFrame
            df = pd.DataFrame(predictions["predictions"])
            
            if len(df) > 0:
                # Format display
                display_df = df[[
                    "home_team", "away_team", "competition", "predicted_outcome",
                    "confidence", "recommended_odds", "match_date"
                ]].copy()
                
                display_df["confidence"] = display_df["confidence"].apply(lambda x: f"{x:.1%}")
                display_df["recommended_odds"] = display_df["recommended_odds"].apply(
                    lambda x: f"{x:.2f}x" if pd.notna(x) else "N/A"
                )
                display_df.columns = [
                    "Home Team", "Away Team", "Competition", "Prediction",
                    "Confidence", "Odds", "Date"
                ]
                
                st.dataframe(display_df, use_container_width=True, hide_index=True)
                
                # Download button
                csv = df.to_csv(index=False)
                st.download_button(
                    label="📥 Download Predictions (CSV)",
                    data=csv,
                    file_name=f"predictions_{datetime.now().strftime('%Y%m%d')}.csv",
                    mime="text/csv"
                )
            else:
                st.info("No predictions available.")
                
        except Exception as e:
            st.error(f"Error loading predictions: {e}")
    
    with tab3:
        st.header("📈 Performance Statistics")
        
        # Load historical predictions if available
        predictions_dir = Path("data/predictions")
        if predictions_dir.exists():
            prediction_files = list(predictions_dir.glob("*.json"))
            if prediction_files:
                st.info(f"Found {len(prediction_files)} historical prediction files.")
                # TODO: Implement performance tracking
                st.info("Performance tracking coming soon!")
            else:
                st.info("No historical predictions found yet.")
        else:
            st.info("Predictions directory not found. Statistics will be available after generating predictions.")

if __name__ == "__main__":
    main()

