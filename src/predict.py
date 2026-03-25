import pickle
import time
from constants import MODELS_DIR


def _get_model_path(experiment_index, subject_id):
    return MODELS_DIR / f"model_exp{experiment_index}_subj{subject_id:03d}.pkl"


def predict(experiment_index, subject_id):
    try:
        # Load model and test data
        model_path = _get_model_path(experiment_index, subject_id)
        with open(model_path, "rb") as f:
            data = pickle.load(f)

        clf = data["model"]
        X_test = data["X_test"]
        y_test = data["y_test"]

        # Print header
        print("epoch nb: [prediction] [truth] equal?")

        correct_count = 0
        # Make predictions
        for idx, x in enumerate(X_test):
            start = time.time()
            pred = clf.predict([x])[0]
            elapsed = time.time() - start

            if elapsed > 2.0:
                raise RuntimeError(
                    f"Prediction exceeded 2.0s threshold: {elapsed:.4f}s"
                )

            truth = y_test[idx]
            is_correct = pred == truth
            if is_correct:
                correct_count += 1

            print(f"epoch {idx:02d}: [{pred + 1}] [{truth + 1}] {is_correct}")

        # Print accuracy
        accuracy = correct_count / len(y_test)
        print(f"Accuracy: {accuracy:.4f}")
    except FileNotFoundError:
        raise FileNotFoundError(
            f"Model not found for experiment {experiment_index}, subject {subject_id}. Run 'python src/mybci.py {experiment_index} {subject_id} train' first."
        )
    except Exception as e:
        raise RuntimeError(f"Prediction failed: {e}")
