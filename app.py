from pathlib import Path

import pandas as pd
import streamlit as st

from src.inference import predict_stock_direction


PROJECT_ROOT = Path(__file__).parent
FEATURED_DIRECTORY = PROJECT_ROOT / "data" / "processed" / "featured_stocks"
MODELING_DIRECTORY = PROJECT_ROOT / "data" / "processed" / "modeling"
MODEL_PATH = PROJECT_ROOT / "models" / "bilstm.keras"


st.set_page_config(
    page_title="StockSense",
    page_icon="📈",
    layout="wide",
)

st.title("StockSense")
st.caption("Next-day stock-movement analysis using historical market features.")

stock_files = sorted(FEATURED_DIRECTORY.glob("*.parquet"))
symbols = [file_path.stem for file_path in stock_files]

if not symbols:
    st.error("No featured stock files were found.")
    st.stop()

symbol = st.selectbox("Select a stock", symbols)

if not MODEL_PATH.exists():
    st.warning("The BiLSTM model has not been saved yet.")
    st.stop()

if st.button("Generate prediction"):
    with st.spinner("Generating prediction..."):
        result = predict_stock_direction(
            symbol=symbol,
            featured_directory=FEATURED_DIRECTORY,
            modeling_directory=MODELING_DIRECTORY,
            model_path=MODEL_PATH,
        )

    left, middle, right = st.columns(3)
    left.metric("Stock", result["symbol"])
    middle.metric("Predicted direction", result["direction"])
    right.metric(
        "Probability of upward movement",
        f"{result['probability_up']:.2%}",
    )

    st.write(f"Latest data date: {result['latest_date']}")
    st.write(f"Latest adjusted close: {result['latest_adj_close']:.2f}")

    featured_data = pd.read_parquet(
        FEATURED_DIRECTORY / f"{symbol}.parquet"
    )
    st.subheader("Recent adjusted-close history")
    st.line_chart(
        featured_data.set_index("date")["adj_close"].tail(120)
    )

st.info(
    "This is an analytical prediction demo, not financial advice or a "
    "guarantee of future returns."
)
