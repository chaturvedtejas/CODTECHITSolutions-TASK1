# CODTECHITSolutions-TASK1

Name: M CHATURVED TEJAS

Company: CODTECH IT SOLUTIONS

ID: CT6AI335

Domain: ARTIFICAL INTELLIGENCE

Duration: from JULY 20th, 2024 to SEPTEMBER 5th, 2024.

Mentor: MUZAMMIL AHMED

## What it does

Turns a raw CSV table into clean numbers that a machine learning model can use:

1. drops repeated rows and rows without a target
2. splits into 80% training and 20% test rows
3. fills empty cells (median for numbers, most common value for text)
4. scales numbers to mean 0 and spread 1
5. turns text into one column per category

Steps 3 to 5 are learned from the training rows only, so nothing about the test rows leaks into training.

## Run it

```bash
pip install -r requirements.txt
python preprocess.py                               # example: penguins.csv
python preprocess.py RawData.csv --target price    # your own file
```

The result is saved as `prepared/train.csv` and `prepared/test.csv`.

`penguins.csv` is the [Palmer Penguins](https://allisonhorst.github.io/palmerpenguins/) dataset (Horst, Hill and Gorman, 2020; CC0): 344 real penguins with text columns and empty cells.

## Tests

```bash
pip install -r requirements-dev.txt
pytest
```

## Original output (September 2024)

This is a screenshot of the first version, which ran in Google Colab on a different file.

![Screenshot 2024-09-04 172023](https://github.com/user-attachments/assets/bcfb0652-0923-4d02-9b77-97a974f9d1fd)
