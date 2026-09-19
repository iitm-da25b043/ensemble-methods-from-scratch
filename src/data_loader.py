import csv

##################################################################
# DO NOT MODIFY THIS FILE
##################################################################

def load_titanic_data(filepath, is_train=True):
    """
    Parses Titanic CSV files into feature matrices (X) and label lists (y).
    Uses basic encoding for numerical and categorical attributes without third-party libraries.
    """
    X = []
    y = []

    # Features selected for splitting: [Pclass, Sex (0/1), Age, SibSp, Parch, Fare]
    with open(filepath, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        for row in reader:
            # Parse target variable if train set
            if is_train:
                y.append(int(row['Survived']))

            # Feature processing
            pclass = float(row['Pclass']) if row['Pclass'] else 3.0
            sex = 1.0 if row['Sex'] == 'female' else 0.0
            age = float(row['Age']) if row['Age'] else 28.0  # Default median imputation
            sibsp = float(row['SibSp']) if row['SibSp'] else 0.0
            parch = float(row['Parch']) if row['Parch'] else 0.0
            fare = float(row['Fare']) if row['Fare'] else 14.45

            X.append([pclass, sex, age, sibsp, parch, fare])

    feature_names = ['Pclass', 'Sex', 'Age', 'SibSp', 'Parch', 'Fare']
    if is_train:
        return X, y, feature_names
    return X, feature_names