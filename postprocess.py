
import argparse
from os import mkdir
from pathlib import Path

import pandas as pd

from save_model_metrics import save_model_metrics
from utils.metrics import print_and_save_metrics_summary


# Here we only keep the genes that were significant in the training set,
#  and recalculate metrics on those genes only.
def postprocess(
    directory: Path
):
    per_gene_metrics = pd.read_csv(directory / "trained_per_gene.csv", index_col=0)
    significant_only = per_gene_metrics[per_gene_metrics['significant'] & per_gene_metrics['pearson_r'].notnull()]

    preds_and_targets_pd = pd.read_csv(directory / "test_predictions.csv", index_col=0)

    preds_np = preds_and_targets_pd.loc[:,[f"Pred {k}" for k in significant_only.index]].to_numpy()
    targets_np = preds_and_targets_pd.loc[:,[f"Target {k}" for k in significant_only.index]].to_numpy()

    postprocess_dir = directory / "postprocessed"
    postprocess_dir.mkdir(parents=True, exist_ok=True)



    print("post process ──────────────────────────────────────────────")
    print(f"output_dir={postprocess_dir}")
    print(f"preds_np.shape={preds_np.shape}, preds_np.size={preds_np.size}, preds_np.empty={preds_np.size == 0}")
    print(f"targets_np.shape={targets_np.shape}, targets_np.size={targets_np.size}, targets_np.empty={targets_np.size == 0}")
    print(f"sample_ids.shape={preds_and_targets_pd.index.to_numpy().shape}, sample_ids.size={preds_and_targets_pd.index.to_numpy().size}, sample_ids.empty={preds_and_targets_pd.index.to_numpy().size == 0}")
    print(f"gene_names_count={len(significant_only.index.tolist())}")

    _, _, test_metrics_significant = save_model_metrics(
        output_dir=postprocess_dir,
        preds_np = preds_np,
        targets_np = targets_np,
        sample_ids = preds_and_targets_pd.index.to_numpy(),
        meta = { "gene_names": significant_only.index.tolist() },
    )

    print_and_save_metrics_summary(test_metrics_significant, output_dir=postprocess_dir, split="test")

    return test_metrics_significant




def postprocess_run():
    parser = argparse.ArgumentParser(description="RadiogenomicsTransformer Postprocessing")
    parser.add_argument("--dir", type=str, required=True, help="Directory containing input files")

    args = parser.parse_args()
    directory = Path(args.dir)

    postprocess(directory)

    


if __name__ == "__main__":
    postprocess_run()