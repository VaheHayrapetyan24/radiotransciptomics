import pandas as pd


def combine_radiomics_csvs(
    old_csv: str = "data/radiomics_features.csv",
    new_csv: str = "data/radiomics_features_new.csv",
    output_csv: str = "data/radiomics_features_complete.csv",
) -> pd.DataFrame:
    df_old = pd.read_csv(old_csv)
    df_new = pd.read_csv(new_csv)

    combined = pd.concat([df_old, df_new], ignore_index=True)
    combined = combined.sort_values(by="Case ID").reset_index(drop=True)
    combined.to_csv(output_csv, index=False)

    return combined


if __name__ == "__main__":
    combine_radiomics_csvs()
