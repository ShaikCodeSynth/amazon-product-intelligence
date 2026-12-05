"""Click through the real app pages without a browser (Streamlit AppTest).

Uses the real registered models in models/; skipped if they have not been trained yet.
Predictions go to a temporary log (see conftest), never to the real one.
"""

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

PROJECT = Path(__file__).resolve().parents[2]
pytestmark = pytest.mark.skipif(
    not (PROJECT / "models" / "registry.json").exists(),
    reason="train the models first: python -m src.modeling.main",
)
PAGES = [
    "app/home.py",
    "app/pages/1_Predict_Product.py",
    "app/pages/2_Batch_Predict.py",
    "app/pages/3_Model_Info.py",
    "app/pages/4_Monitoring.py",
    "app/pages/5_Model_Registry.py",
]
MODES = ["reviewed", "new_listing"]


def open_page(page: str, mode: str = "reviewed") -> AppTest:
    at = AppTest.from_file(str(PROJECT / page), default_timeout=120)
    at.session_state["mode"] = mode
    return at.run()


def test_entry_point_opens_home():
    at = AppTest.from_file(str(PROJECT / "app/streamlit_app.py"), default_timeout=60).run()
    assert not at.exception
    assert any("Amazon Product Rating Predictor" in m.value for m in at.markdown)  # hero banner


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("page", PAGES)
def test_page_loads_without_errors(page, mode):
    assert not open_page(page, mode).exception


@pytest.mark.parametrize("mode", MODES)
def test_form_prediction(mode):
    at = open_page(PAGES[1], mode)
    at.button[0].click().run()  # the Predict button
    shown = " ".join(m.value for m in at.markdown)
    assert "HIGH RATING" in shown or "NOT HIGH" in shown  # the result card
    assert not at.exception


def test_new_listing_form_has_no_review_fields():
    reviewed = open_page(PAGES[1], "reviewed")
    new = open_page(PAGES[1], "new_listing")
    assert len(new.text_area) < len(reviewed.text_area)
    assert len(new.number_input) == 2  # the two prices only


def test_form_shows_input_error():
    at = open_page(PAGES[1])
    at.number_input[1].set_value(5000.0)  # discounted > actual price
    at.button[0].click().run()
    assert "cannot be higher than actual price" in at.error[0].value


@pytest.mark.parametrize("mode, broken", [("reviewed", "2"), ("new_listing", "1")])
def test_batch_with_sample_file(mode, broken):
    at = open_page(PAGES[2], mode)
    at.button[0].click().run()  # "Use the sample file"
    metrics = {m.label: m.value for m in at.metric}
    # reviewed: bad prices + empty titles; new_listing does not need titles
    assert metrics["Rows with problems"] == broken


@pytest.mark.parametrize("mode", MODES)
def test_home_shows_the_chosen_model_first(mode):
    at = open_page(PAGES[0], mode)
    first = next(s.value for s in at.subheader if "`" in s.value)  # first model card
    assert "selected" in first and ("New listing" in first) == (mode == "new_listing")
