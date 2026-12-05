"""Shared test data: a small clean-looking dataset with known answers."""

import matplotlib.pyplot as plt
import pandas as pd
import pytest

from src.analysis import charts
from src.analysis.config import load_config
from src.analysis.data_loader import AnalysisData


@pytest.fixture
def cfg():
    config = load_config()
    config["settings"]["top_n"] = 3
    config["settings"]["min_category_products"] = 2
    charts.setup(config["charts"])
    yield config
    plt.close("all")  # free figures made by the tests


@pytest.fixture
def data():
    """6 products in 3 categories; category 'Toys' has only 1 product."""
    products = pd.DataFrame(
        {
            "product_id": ["P1", "P2", "P3", "P4", "P5", "P6"],
            "product_name": ["Cable A", "Cable B", "Kettle", "Mixer", "Lamp", "Toy Car"],
            "main_category": ["Electronics", "Electronics", "Home", "Home", "Home", "Toys"],
            "sub_category": ["Cables", "Cables", "Kitchen", "Kitchen", "Lighting", "Cars"],
            "discounted_price": [100.0, 300.0, 800.0, 2000.0, 6000.0, 150.0],
            "actual_price": [400.0, 600.0, 1000.0, 2500.0, 8000.0, 150.0],
            "discount_percentage": [75.0, 50.0, 20.0, 20.0, 25.0, 0.0],
            "rating": [4.0, 4.2, 3.0, 4.5, 4.4, 5.0],
            "rating_count": pd.array([1000, 1000, 50, 300, 20, 5], dtype="Int64"),
        }
    )
    reviews = pd.DataFrame(
        {
            "product_id": ["P1", "P1", "P2", "P2", "P3", "P4", "P5", "P6"],
            "review_position": [1, 2, 1, 2, 1, 1, 1, 1],
            "review_id": ["R1", "R2", "R1", "R3", "R4", "R5", "R6", "R7"],  # R1 shared
            "user_id": ["U1", "U2", "U1", "U3", "U3", "U4", "U5", "U6"],  # U3 wrote 2
            "user_name": ["a", "b", "a", "c", "c", "d", "e", "f"],
        }
    )
    return AnalysisData(products, reviews)
