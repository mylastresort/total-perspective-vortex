from constants import EXPERIMENTS, T_MIN, T_MAX
from utils import (
    get_experiment_data,
    get_concatenated_raw,
    standardize_raws,
    set_montage,
    filter_raws,
    plot_raws,
)


def visualize(experiment_index, subject_id):
    try:
        exp_name = list(EXPERIMENTS.keys())[experiment_index]
        cfg = EXPERIMENTS[exp_name]
        runs = cfg["runs"]

        raw_fnames = get_experiment_data(subject_id, runs)
        concatenated_edfs = get_concatenated_raw(raw_fnames)
        standardize_raws(concatenated_edfs)
        set_montage(concatenated_edfs)

        print(f"Visualizing experiment '{exp_name}' for subject {subject_id:03d}")
        print(f"Time window: {T_MIN} to {T_MAX} seconds")
        print("Showing raw signal before filtering...")
        plot_raws(concatenated_edfs, set_matplotlib=True)

        filter_raws(concatenated_edfs)
        print("Showing raw signal after filtering...")
        plot_raws(concatenated_edfs, set_matplotlib=True)
    except FileNotFoundError as e:
        raise FileNotFoundError(f"Data not found for subject {subject_id}: {e}")
    except Exception as e:
        raise RuntimeError(
            f"Visualization failed for experiment {experiment_index}, subject {subject_id}: {e}"
        )
