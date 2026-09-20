# Week 09 - Classification - Bagging & Boosting 

This is assignment for week 9 on Classification using Bagging and Boosting Techniques

## Tasks

A) Open the folder `src/` and complete the functions:
There are two files, data_utils.py and mnist_utils.py that should not be changed.
- data_utils.py loads train and test sets for titanic dataset. 
- mnist_utils.py loads train and test sets for mnist digit classification dataset. 

I) implement the random forest algorithm, a bagging technique in random_forest.py
II) complete the adaboost algorithm in adaboost.py 
III) implement multiclass logistic regression in multiclass_logistic.py
IV) implement categorical cross entropy and top_k accuracy in multiclass_metrics.py
Note: Random forest natively handles multi class. There are test cases to evaluate the 
random forest algorithm on multiclass data. 

B) Testing your code

In the main folder, run unit test using the following command, 
and verify that all the tests pass.
```bash 
python -m unittest discover
```

To run specific tests, run the following
```bash 
python -m unittest tests/test_public_adaboost.py
```

C) Linting

1. Style check your code with flake8 and pylint
```bash 
flake8 src/
```
Run flake8 and update the code to remove the warnings.
Rerun flake8 to ensure there are no warnings

```bash 
pylint src/
```

Run pylint to assess code quality. Make required changes
Rerun pylint to ensure that quality score is high

2. Update your code style with black, to fix style errors
```bash 
black src/
```
Use black as the final formatting tool, after running flake8 and pylint.

D) Submission

After completion of your code, commit it to your repository. Ensure frequent, incremental submissions.
The final submission before deadline will be used for testing.

Do **not** modify test files or any other files, except the ones in src/.

## Dependencies

Install dependencies:

``` bash
pip install -r requirements.txt
```
