"""Shared test data: a tiny raw-looking dataset with known problems."""

import pandas as pd
import pytest

from src.cleaning.config import load_config


@pytest.fixture
def cfg():
    """The real project config."""
    return load_config()


@pytest.fixture
def raw_df():
    """5 rows, read like the raw CSV (all text), with known problems:
    - row 2 repeats product A1 with a higher rating_count (should be kept)
    - row 3 has rating '|'          (placeholder)
    - row 4 has an empty rating_count and extra spaces in the name
    """
    return pd.DataFrame(
        {
            "product_id": ["A1", "B2", "A1", "C3", "D4"],
            "product_name": ["Cable", "Charger", "Cable", "Mouse", "  Big   TV  "],
            "category": [
                "Computers&Accessories|Accessories&Peripherals|Cables&Accessories|Cables|USBCables",
                "Electronics|Mobiles&Accessories|MobileAccessories|Chargers",
                "Computers&Accessories|Accessories&Peripherals|Cables&Accessories|Cables|USBCables",
                "Computers&Accessories|Accessories&Peripherals|Mice",
                "Electronics|HomeTheater,TV&Video|Televisions|SmartTelevisions",
            ],
            "discounted_price": ["₹399", "₹199", "₹399", "₹1,299", "₹24,999"],
            "actual_price": ["₹1,099", "₹349", "₹1,099", "₹1,999", "₹39,999"],
            "discount_percentage": ["64%", "43%", "64%", "35%", "38%"],
            "rating": ["4.2", "4.0", "4.2", "|", "4.5"],
            "rating_count": ["24,269", "43,994", "1,79,691", "5,000", ""],
        },
        dtype=str,
    )
