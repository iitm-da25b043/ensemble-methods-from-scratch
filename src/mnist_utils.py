from src.multiclass_logistic import load_csv

###########################################################
# DO NOT MODIFY THIS FILE 
###########################################################

def preprocess_mnist(filepath, is_train=True):
    headers, rows = load_csv(filepath)

    X, y = [], []
    for row in rows:
        if is_train:
            label = int(row[0])
            pixel_start = 1
        else:
            label = None
            pixel_start = 0

        # Scale pixel values [0, 255] -> [0.0, 1.0] for convergence stability
        pixels = [float(pixel) / 255.0 for pixel in row[pixel_start:]]

        X.append(pixels)
        if is_train:
            y.append(label)

    return (X, y) if is_train else X