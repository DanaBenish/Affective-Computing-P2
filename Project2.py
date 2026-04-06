import sys
import csv
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GroupKFold
from sklearn.metrics import accuracy_score, confusion_matrix, precision_score, recall_score

def extract_features(data_list):
    """
    Given a list of numbers (physiological signal),
    return [mean, variance, min, max]
    """
    data = np.array(data_list)

    return [
        np.mean(data),
        np.var(data),
        np.min(data),
        np.max(data)
    ]

def load_data(file_path, selected_type):
    """Convert the raw CSV rows into feature matrix X, label vector y, and groups."""

    type_map = {
        'dia': 'BP Dia_mmHg',
        'sys': 'LA Systolic BP_mmHg',
        'eda': 'EDA_microsiemens',
        'res': 'Respiration Rate_BPM',
    }
    valid_types = set(type_map)
    if selected_type != 'all' and selected_type not in valid_types:
        raise ValueError(f"Unknown data type '{selected_type}'. Use dia, sys, eda, res, or all.")

    requested_types = list(type_map) if selected_type == 'all' else [selected_type]
    grouped_rows = {}

    with open(file_path, newline='') as csv_file:
        reader = csv.reader(csv_file)
        for row_number, row in enumerate(reader, start=1):
            if len(row) < 4:
                continue

            subject = row[0].strip()
            data_type = row[1].strip()
            label = row[2].strip()

            if data_type not in type_map.values():
                continue

            if label not in {'Pain', 'No Pain'}:
                raise ValueError(f"Unexpected class label '{label}' on row {row_number}.")

            values = []
            for value in row[3:]:
                value = value.strip()
                if value == '':
                    continue
                values.append(float(value))

            grouped_rows.setdefault((subject, label), {})[data_type] = values

    subjects = []
    features = []
    labels = []

    for (subject, label), type_rows in grouped_rows.items():
        row_features = []

        for requested_type in requested_types:
            real_type = type_map[requested_type]
            values = type_rows.get(real_type)

            if not values:
                row_features.extend([0, 0, 0, 0])
            else:
                row_features.extend(extract_features(values))

        features.append(row_features)
        labels.append(1 if label == 'Pain' else 0)
        subjects.append(subject)

    return np.array(features), np.array(labels), np.array(subjects)


def run_model(X, y, subjects):
    """
    Perform 10-fold cross-validation (by subject)
    """

    gkf = GroupKFold(n_splits=10)

    total_cm = np.zeros((2, 2))
    acc_list, prec_list, rec_list = [], [], []

    for train_idx, test_idx in gkf.split(X, y, groups=subjects):

        X_train, X_test = X[train_idx], X[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]

        # 🔥 Random Forest model
        model = RandomForestClassifier(
            n_estimators=100,   # number of trees
            random_state=42
        )

        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)

        # metrics
        cm = confusion_matrix(y_test, y_pred)
        total_cm += cm

        acc_list.append(accuracy_score(y_test, y_pred))
        prec_list.append(precision_score(y_test, y_pred, zero_division=0))
        rec_list.append(recall_score(y_test, y_pred, zero_division=0))

    # averages
    avg_cm = total_cm / 10
    avg_acc = np.mean(acc_list)
    avg_prec = np.mean(prec_list)
    avg_rec = np.mean(rec_list)

    return avg_cm, avg_acc, avg_prec, avg_rec


# -----------------------------
# STEP 4: Main
# -----------------------------
def main():
    if len(sys.argv) < 3:
        print("Usage: python Project2.py <data_type> <data_file>")
        return

    data_type = sys.argv[1]   # dia, sys, eda, res, all
    file_path = sys.argv[2]

    # process data
    X, y, subjects = load_data(file_path, data_type)

    # run model
    cm, acc, prec, rec = run_model(X, y, subjects)

    # print results
    print("Confusion Matrix:\n", cm)
    print("Accuracy:", acc)
    print("Precision:", prec)
    print("Recall:", rec)


if __name__ == "__main__":
    main()