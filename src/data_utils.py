from src.random_forest import load_csv

######################################################
# DO NOT MODIFY THIS FILE 
######################################################

def preprocess_titanic(filepath, is_train=True):
    headers, rows = load_csv(filepath)

    # Feature positions from your schema:
    # PassengerId, Survived(train only), Pclass, Name, Sex, Age, SibSp, Parch, Ticket, Fare, Cabin, Embarked
    X, y = [], []

    # Simple median fallbacks
    default_age = 28.0
    default_fare = 14.45

    for row in rows:
        if is_train:
            target = int(row[1])
            feat_start = 2
        else:
            target = None
            feat_start = 1

        pclass = float(row[feat_start]) if row[feat_start] else 3.0
        sex = 1.0 if row[feat_start + 2] == "male" else 0.0
        age = (
            float(row[feat_start + 3])
            if row[feat_start + 3]
            else default_age
        )
        sibsp = float(row[feat_start + 4]) if row[feat_start + 4] else 0.0
        parch = float(row[feat_start + 5]) if row[feat_start + 5] else 0.0
        fare = (
            float(row[feat_start + 7])
            if row[feat_start + 7]
            else default_fare
        )

        embarked_map = {"S": 0.0, "C": 1.0, "Q": 2.0}
        embarked = embarked_map.get(row[feat_start + 9], 0.0)

        feature_vector = [pclass, sex, age, sibsp, parch, fare, embarked]
        X.append(feature_vector)
        if is_train:
            y.append(target)

    return (X, y) if is_train else X