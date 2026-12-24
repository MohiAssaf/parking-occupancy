# Parking Occupancy Detection

Finds free and occupied parking spots in a photo from a fixed camera, using
classical image features and an SVM (support vector machine).

## How it works
1. Read the photo and the four corners of each parking spot.
2. Cut out each spot and straighten it to 80 x 40 pixels.
3. Measure three numbers: edge density, brightness spread and colour strength.
4. An SVM decides for each spot: occupied or free.
5. Draw the result (red = occupied, green = free) with the number of free spots.

## Install
Developed with Python 3.14.
```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

## Try it
```bash
python src/predict.py data/samples/2012-09-14_13_56_23.jpg
```
Add `--check` to compare with the true answers. Mistakes get a yellow X.
The picture is saved in `outputs/`.

Each photo needs an `.xml` file with the same name, containing the spot corners.

## Results
Tested on 49,701 parking spots from days that were not used for training:

| Method | Accuracy | Missed cars | False alarms |
|---|---|---|---|
| Simple rule (brightness spread) | 83.9% | 5,489 | 2,526 |
| SVM, 2 features | 86.4% | 4,338 | 2,400 |
| **SVM, 3 features (final)** | **88.4%** | **3,983** | **1,803** |

## Limitations
- **Light and shadow:** patchy shadow on an empty spot can look like a car, and dark
  or silver cars in shadow can look like empty ground.
- **New parking lots:** in a test on a lot the SVM had never seen, accuracy was 80.2%,
  compared with 89.6% when it had trained on that lot. A new lot needs its own
  training photos.
- **Spot corners:** the app cannot find the parking spots by itself. The corners must
  be given in the `.xml` file.

## Train it again
Download PKLot to `~/datasets/PKLot`, then run from the project folder:
```bash
python src/build_dataset.py
python src/train_svm.py
python src/evaluate.py
```

## Dataset
The sample photos come from PKLot (CC BY 4.0):
P. Almeida, L. S. Oliveira, A. S. Britto Jr., E. J. Silva Jr., A. L. Koerich,
"PKLot - A robust dataset for parking lot classification",
Expert Systems with Applications, 42(11), 2015.
