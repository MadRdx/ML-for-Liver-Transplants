import re
import pandas as pd

def normalize_colname(name: str) -> str:
    """Uppercase and remove underscores (and spaces) so PX_STAT == PXSTAT."""
    if pd.isna(name):
        return ""
    return re.sub(r"[_\s]+", "", str(name).upper())

def build_enc_map(enc_df: pd.DataFrame):
    """
    Build a dict:
        { normalized_col : { value_as_str : actual_value } }
    Dedupes duplicates by keeping the first occurrence.
    Handles both integer (1) and float (1.0) representations.
    """
    req_cols = {"Column", "Value", "Actual"}
    missing = req_cols - set(enc_df.columns)
    if missing:
        raise ValueError(f"Encoding file missing columns: {missing}")

    enc_df = enc_df.copy()
    enc_df["__NORM_COL__"] = enc_df["Column"].map(normalize_colname)

    # Make keys robust by converting Value to string (mapping will be by string compare)
    enc_df["__VAL_STR__"] = enc_df["Value"].astype(str)

    enc_map = {}
    for col_norm, group in enc_df.groupby("__NORM_COL__", dropna=False):
        # Drop duplicates on Value string, keep first
        grp = group.drop_duplicates(subset="__VAL_STR__", keep="first")
        mapping = {}
        for val_str, actual in zip(grp["__VAL_STR__"], grp["Actual"]):
            # Store both int and float representations for numeric values
            mapping[val_str] = actual
            # Also add float representation if value is numeric
            try:
                num_val = float(val_str)
                if num_val == int(num_val):  # Check if it's a whole number
                    # Add both "1" and "1.0" as keys
                    mapping[str(int(num_val))] = actual
                    mapping[str(num_val)] = actual
            except (ValueError, OverflowError):
                # Not a numeric value, skip
                pass
        enc_map[col_norm] = mapping
    return enc_map

def apply_encoding(df: pd.DataFrame, enc_df: pd.DataFrame):
    """
    Replace coded values in df using enc_df mappings.
    - Matches columns by normalized name (underscores/spaces ignored, case-insensitive).
    - Replaces by mapping Value->Actual (string match).
    - Leaves values unmapped as-is.
    Returns (df_transformed, report_df).
    """
    enc_map = build_enc_map(enc_df)

    # Map dataset columns to their normalized name
    col_norm_map = {col: normalize_colname(col) for col in df.columns}

    transformed = df.copy()
    report_rows = []

    for col, col_norm in col_norm_map.items():
        if col_norm in enc_map:
            mapping = enc_map[col_norm]

            # Map by string; preserve original where no match
            s = transformed[col]
            s_str = s.astype(str)
            mapped = s_str.map(mapping)

            # Only replace where a mapping exists; else keep original
            new_col = s.where(mapped.isna(), mapped)

            # Assign back (dtype will typically become 'object' due to strings)
            transformed[col] = new_col

            # Build report
            num_mapped = mapped.notna().sum()
            unique_mapped = mapped.dropna().nunique()
            unmapped_unique = (s_str[ mapped.isna() ]).nunique()

            report_rows.append({
                "column": col,
                "normalized_column": col_norm,
                "mapped_values": int(num_mapped),
                "unique_mapped_values": int(unique_mapped),
                "unique_unmapped_values": int(unmapped_unique)
            })
        else:
            report_rows.append({
                "column": col,
                "normalized_column": col_norm,
                "mapped_values": 0,
                "unique_mapped_values": 0,
                "unique_unmapped_values": transformed[col].astype(str).nunique()
            })

    report_df = pd.DataFrame(report_rows).sort_values(
        ["mapped_values", "unique_mapped_values"], ascending=[False, False]
    ).reset_index(drop=True)

    return transformed, report_df

# -----------------------
# Usage
# -----------------------
# df = pd.read_csv(data_path, na_values=["."])         # your dataset
# enc = pd.read_excel(encoding_path)                   # your encoding dictionary
# df_encoded, mapping_report = apply_encoding(df, enc)

# See columns that had no mapping dictionary:
# print(mapping_report[mapping_report["mapped_values"] == 0][["column"]])

# Save if you want:
# df_encoded.to_csv(out_path, index=False)
# mapping_report.to_csv(report_path, index=False)
