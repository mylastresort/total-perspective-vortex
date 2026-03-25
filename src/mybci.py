import sys

from constants import EXPERIMENTS, MAX_SUBJECTS
from train import train
from predict import predict
from evaluate import evaluate_experiments
from visualize import visualize


def _parse_cli_args(argv):
    if not argv:
        return None

    if len(argv) != 3:
        raise ValueError(
            "Usage: python src/mybci.py | python src/mybci.py <experiment_index> <subject_id> <train|predict|visualize>"
        )

    experiment_index = int(argv[0])
    subject_id = int(argv[1])
    action = argv[2]

    if not 0 <= experiment_index < len(EXPERIMENTS):
        raise ValueError(
            f"experiment_index must be between 0 and {len(EXPERIMENTS) - 1}"
        )

    if not 1 <= subject_id <= MAX_SUBJECTS:
        raise ValueError(f"subject_id must be between 1 and {MAX_SUBJECTS}")

    if action not in {"train", "predict", "visualize"}:
        raise ValueError("action must be 'train', 'predict', or 'visualize'")

    return experiment_index, subject_id, action


def main(argv=None):
    if argv is None:
        argv = sys.argv[1:]

    try:
        parsed_args = _parse_cli_args(argv)
    except (TypeError, ValueError) as exc:
        print(str(exc), file=sys.stderr)
        return 1

    try:
        if parsed_args is None:
            evaluate_experiments()
        else:
            experiment_index, subject_id, action = parsed_args

            if action == "train":
                train(experiment_index, subject_id)
            elif action == "predict":
                predict(experiment_index, subject_id)
            else:
                visualize(experiment_index, subject_id)
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
