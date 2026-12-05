"""Entry point of the Amazon Product Rating Predictor web app.

Start from the project folder (amazon_sales_dataset), with ds_env active:
    streamlit run app/streamlit_app.py
Then open http://localhost:8501 in your browser.

This file only lists the pages (with clear names in the sidebar);
each page lives in its own file.
"""

from pathlib import Path

import streamlit as st

APP_DIR = Path(__file__).resolve().parent

navigation = st.navigation(
    [
        st.Page(APP_DIR / "home.py", title="Home", icon="🏠", default=True),
        st.Page(APP_DIR / "pages" / "1_Predict_Product.py", title="Predict Product", icon="⭐"),
        st.Page(APP_DIR / "pages" / "2_Batch_Predict.py", title="Batch Predict", icon="📄"),
        st.Page(APP_DIR / "pages" / "3_Model_Info.py", title="Model Info", icon="📊"),
        st.Page(APP_DIR / "pages" / "4_Monitoring.py", title="Monitoring", icon="📈"),
        st.Page(APP_DIR / "pages" / "5_Model_Registry.py", title="Model Registry", icon="🗂️"),
    ]
)
navigation.run()
