"""Data quality rules for the cleaned data.

Rule types (all set in the config, section 'validation'):
    unique       - column must have no repeated values      (dataset rule)
    not_null     - column must have no missing values       (row rule)
    ranges       - value must be within [min, max]          (row rule)
    comparisons  - e.g. discounted_price <= actual_price    (row rule)
    patterns     - whole value must match a format          (row rule)

Rows that break a row rule are moved to quarantine with the reason.
A broken dataset rule (e.g. duplicate IDs) stops the pipeline.
"""

import operator
from dataclasses import dataclass

import pandas as pd

OPERATORS = {"<": operator.lt, "<=": operator.le, ">": operator.gt,
             ">=": operator.ge, "==": operator.eq, "!=": operator.ne}


@dataclass
class RuleResult:
    rule: str
    failed: int
    level: str  # "row" or "dataset"

    @property
    def passed(self) -> bool:
        return self.failed == 0


@dataclass
class ValidationResult:
    valid: pd.DataFrame
    invalid: pd.DataFrame
    rules: list[RuleResult]

    @property
    def dataset_ok(self) -> bool:
        return all(r.passed for r in self.rules if r.level == "dataset")


def validate(df: pd.DataFrame, cfg: dict) -> ValidationResult:
    rules_cfg = cfg["validation"]
    results: list[RuleResult] = []
    reasons = pd.Series("", index=df.index, dtype="object")

    def flag(mask: pd.Series, rule: str) -> None:
        mask = mask.fillna(False).astype(bool)
        reasons[mask] = reasons[mask] + rule + "; "
        results.append(RuleResult(rule, int(mask.sum()), "row"))

    # ---- dataset rules ----------------------------------------------
    for col in rules_cfg.get("unique", []):
        dupes = int(df[col].duplicated().sum())
        results.append(RuleResult(f"{col} is unique", dupes, "dataset"))

    # ---- row rules --------------------------------------------------
    for col in rules_cfg.get("not_null", []):
        flag(df[col].isna(), f"{col} not null")

    for col, (low, high) in rules_cfg.get("ranges", {}).items():
        bad = pd.Series(False, index=df.index)
        if low is not None:
            bad |= df[col] < low
        if high is not None:
            bad |= df[col] > high
        label = f"{col} in [{low if low is not None else '-inf'}, " \
                f"{high if high is not None else 'inf'}]"
        flag(bad, label)

    for left, op, right in rules_cfg.get("comparisons", []):
        ok = OPERATORS[op](df[left], df[right])
        flag(~ok & df[left].notna() & df[right].notna(), f"{left} {op} {right}")

    for col, pattern in rules_cfg.get("patterns", {}).items():
        values = df[col].astype("string")
        ok = values.str.fullmatch(pattern)
        flag(~ok.fillna(False) & values.notna(), f"{col} matches format")

    bad_rows = reasons != ""
    invalid = df[bad_rows].copy()
    invalid["quarantine_reason"] = reasons[bad_rows].str.rstrip("; ")
    return ValidationResult(df[~bad_rows].reset_index(drop=True), invalid, results)
