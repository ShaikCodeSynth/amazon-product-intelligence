"""Step: split the category path into separate columns.

    'Computers&Accessories|Accessories&Peripherals|Cables&Accessories|Cables|USBCables'
        main_category = 'Computers & Accessories'
        sub_category  = 'Accessories & Peripherals'
        product_type  = 'USB Cables'
"""

import re

import pandas as pd

from . import StepResult


def readable(name: str) -> str:
    """'HomeTheater,TV&Video' -> 'Home Theater, TV & Video', 'USBCables' -> 'USB Cables'."""
    if not isinstance(name, str):
        return name
    name = re.sub(r"(?<=[a-z])(?=[A-Z])", " ", name)        # homeTheater -> home Theater
    name = re.sub(r"(?<=[A-Z])(?=[A-Z][a-z])", " ", name)   # USBCables   -> USB Cables
    name = re.sub(r"\s*&\s*", " & ", name)                  # TV&Video    -> TV & Video
    name = re.sub(r"\s*,\s*", ", ", name)                   # a,b         -> a, b
    return re.sub(r"\s+", " ", name).strip()


def split_levels(series: pd.Series, separator: str, positions: dict[str, int],
                 make_readable: bool = True) -> pd.DataFrame:
    """Return one column per requested level position."""
    levels = series.str.split(separator, regex=False)
    result = pd.DataFrame(index=series.index)
    for name, pos in positions.items():
        values = levels.str[pos]
        result[name] = values.map(readable) if make_readable else values
    return result


def run(df: pd.DataFrame, cfg: dict) -> StepResult:
    rule = cfg["category_split"]
    source = rule["source"]
    out = df.copy()

    new = split_levels(out[source], rule["separator"], rule["new_columns"],
                       rule.get("readable_names", True))

    # Insert the new columns right after the source column
    insert_at = out.columns.get_loc(source) + 1
    for offset, col in enumerate(new.columns):
        out.insert(insert_at + offset, col, new[col])
    if not rule.get("keep_source", True):
        out = out.drop(columns=source)

    depth = out[source].str.count(re.escape(rule["separator"])) + 1
    details = {"Category depth": f"{depth.min()} to {depth.max()} levels"}
    for col in new.columns:
        top = out[col].value_counts().index[0]
        details[col] = f"{out[col].nunique():,} unique | top: {top}"
    details["Columns added"] = ", ".join(new.columns)
    return StepResult(out, details)
