"""Click through the real app pages without a browser (Streamlit AppTest).

Uses the real trained model in models/; skipped if it has not been trained yet.
"""

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

PROJECT = Path(__file__).resolve().parents[2]
pytestmark = pytest.mark.skipif(not (PROJECT / "models" / "high_rating_model.joblib").exists(),
                                reason="train the model first: python -m src.modeling.main")
PAGES = ["app/home.py", "app/pages/1_Predict_Product.py",
         "app/pages/2_Batch_Predict.py", "app/pages/3_Model_Info.py"]


def test_entry_point_opens_home():
    at = AppTest.from_file(str(PROJECT / "app/streamlit_app.py"), default_timeout=60).run()
    assert not at.exception
    assert at.title[0].value.endswith("Amazon Product Rating Predictor")


@pytest.mark.parametrize("page", PAGES)
def test_page_loads_without_errors(page):
    at = AppTest.from_file(str(PROJECT / page), default_timeout=60).run()
    assert not at.exception


def test_form_prediction():
    at = AppTest.from_file(str(PROJECT / PAGES[1]), default_timeout=60).run()
    at.button[0].click().run()                              # the Predict button
    labels = [m.label for m in at.metric]
    assert labels == ["Prediction", "Chance of a high rating", "Confidence"]


def test_form_shows_input_error():
    at = AppTest.from_file(str(PROJECT / PAGES[1]), default_timeout=60).run()
    at.number_input[1].set_value(5000.0)                    # discounted > actual price
    at.button[0].click().run()
    assert "cannot be higher than actual price" in at.error[0].value


def test_batch_with_sample_file():
    at = AppTest.from_file(str(PROJECT / PAGES[2]), default_timeout=60).run()
    at.button[0].click().run()                              # "Use the sample file"
    metrics = {m.label: m.value for m in at.metric}
    assert metrics["Rows with problems"] == "2"             # the 2 broken sample rows
