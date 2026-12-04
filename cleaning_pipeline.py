import numpy as np
import pandas as pd


def clean_agent_data(txns: pd.DataFrame, agents: pd.DataFrame) -> tuple[pd.DataFrame, list[dict]]:
    """
    Audit, clean, validate, and enrich mobile-money agent transaction records.

    Parameters
    ----------
    txns : pd.DataFrame
        Raw transaction extract containing txn_id, agent_id, txn_type, amount, and txn_date.
    agents : pd.DataFrame
        Agent master register containing agent_id, county, and onboarded.

    Returns
    -------
    tuple[pd.DataFrame, list[dict]]
        - clean_df: Cleaned and merged transaction DataFrame with standardised types,
          imputation/outlier flags, ISO dates, and agent county details.
        - log: List of dictionaries documenting every cleaning step and affected row count.
    """
    df = txns.copy()
    log = []

    # 1. Uniqueness: Drop duplicate transaction IDs
    initial_rows = len(df)
    dup_count = int(df.duplicated(subset=["txn_id"]).sum())
    df = df.drop_duplicates(subset=["txn_id"], keep="first").copy()
    log.append({
        "step": "Deduplication",
        "dimension": "Uniqueness",
        "action": "Dropped duplicate txn_id rows (kept first occurrence)",
        "rows_affected": dup_count,
        "rows_remaining": len(df),
    })

    # 2. Consistency: Standardise txn_type to 'Deposit' and 'Withdrawal'
    raw_types = df["txn_type"].astype(str)
    non_standard_types = int((~raw_types.isin(["Deposit", "Withdrawal"])).sum())
    df["txn_type"] = df["txn_type"].astype(str).str.strip().str.title()
    invalid_types = int((~df["txn_type"].isin(["Deposit", "Withdrawal"])).sum())
    log.append({
        "step": "Standardise txn_type",
        "dimension": "Consistency",
        "action": "Stripped whitespace and applied title case ('Deposit', 'Withdrawal')",
        "rows_affected": non_standard_types,
        "rows_remaining": len(df),
    })
    if invalid_types > 0:
        raise ValueError(f"Unexpected txn_type values found: {invalid_types}")

    # 3. Validity & Types: Parse numeric amount and ISO txn_date
    slash_dates = int(df["txn_date"].astype(str).str.contains("/").sum())
    df["txn_date"] = pd.to_datetime(df["txn_date"], format="mixed").dt.strftime("%Y-%m-%d")
    log.append({
        "step": "Standardise txn_date",
        "dimension": "Validity",
        "action": "Parsed mixed date formats ('/' and '-') to ISO YYYY-MM-DD",
        "rows_affected": slash_dates,
        "rows_remaining": len(df),
    })

    df["amount"] = pd.to_numeric(df["amount"], errors="coerce")

    # 4. Completeness: Flag and impute missing/invalid amounts using median
    missing_amt_count = int(df["amount"].isna().sum())
    df["amount_imputed"] = df["amount"].isna()
    median_amount = float(df["amount"].median())
    df["amount"] = df["amount"].fillna(median_amount)
    log.append({
        "step": "Impute missing amounts",
        "dimension": "Completeness",
        "action": f"Flagged missing/N/A amounts (amount_imputed) and imputed with median (KES {median_amount:,.1f})",
        "rows_affected": missing_amt_count,
        "rows_remaining": len(df),
    })

    # 5. Accuracy / Outliers: Flag statistical outliers via 1.5 * IQR rule (retain records)
    q1 = df["amount"].quantile(0.25)
    q3 = df["amount"].quantile(0.75)
    iqr = q3 - q1
    lower_bound = q1 - 1.5 * iqr
    upper_bound = q3 + 1.5 * iqr
    df["is_outlier"] = (df["amount"] < lower_bound) | (df["amount"] > upper_bound)
    outlier_count = int(df["is_outlier"].sum())
    log.append({
        "step": "Flag IQR outliers",
        "dimension": "Accuracy",
        "action": f"Flagged amounts outside [KES {lower_bound:,.2f}, KES {upper_bound:,.2f}] in is_outlier; retained for review",
        "rows_affected": outlier_count,
        "rows_remaining": len(df),
    })

    # 6. Referential Integrity / Merge: Left join onto agent register
    clean_df = df.merge(agents[["agent_id", "county", "onboarded"]], on="agent_id", how="left")
    unknown_agents = int(clean_df["county"].isna().sum())
    clean_df["county"] = clean_df["county"].fillna("Unknown")
    log.append({
        "step": "Merge agent register",
        "dimension": "Integrity",
        "action": "Left-joined agents register on agent_id; labelled unmatched agents as 'Unknown' county",
        "rows_affected": unknown_agents,
        "rows_remaining": len(clean_df),
    })

    assert len(clean_df) == initial_rows - dup_count, "Row count mismatch after merge!"
    return clean_df, log
