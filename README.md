# Ensemble Methods from Scratch

Random forest, AdaBoost and multiclass logistic regression in plain Python, with no NumPy or scikit-learn.

## Results

Titanic survival, on a random 80/20 split of the training file (179 held-out passengers, seed 42):

| Model | Accuracy |
|---|---|
| Always predict the majority class | 62.6% |
| Random forest (20 trees, depth 5) | 81.6% |
| AdaBoost (20 stumps) | 82.7% |

This is a single small split, so the gap between the two models is not meaningful.

## Run it

Needs only Python 3:

```bash
python -m unittest discover
```

## Credits

Coursework for the DA2401 Machine Learning Lab at IIT Madras. The course provided the starter code, tests and data; I completed the implementations.
