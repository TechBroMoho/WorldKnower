# WorldKnower

WorldKnower is a machine learning project that predicts which country a street-view photo was taken in. Inspired by [GeoKnowr](https://github.com/callaunchpad/GeoKnowr).

Using a dataset of 43K images across 40 countries, our ResNet50 and EfficientNet-B0 ensemble achieved 87% top-5 country accuracy.

## Live Demo

**[worldknower.swapnilbotu.com](https://worldknower.swapnilbotu.com)**

Upload a street-view photo to see the model's predictions. The website was developed by [Swapnil Botu](https://swapnilbotu.com) and uses EfficientNet-B0 for faster predictions.

## Getting Started

Use Python 3.11 or newer and install the dependencies:

```bash
pip install -r requirements.txt
```

Download the dataset separately and place the images in data/processed/ and the corresponding CSV files in data/splits/.

Each CSV should follow this format:

```csv
path,country
France/image001.jpg,France
Japan/image002.jpg,Japan
```

## Training

```bash
python -m src.train --architecture resnet50 --dataset-root data/processed
```

The best model is saved in `results/checkpoints/`.

For GPU training, use our existing Google Colab notebook.

## Evaluation

```bash
python src/evaluate.py --checkpoint results/checkpoints/best_resnet50.pth --split-csv data/splits/test.csv --dataset-root data/processed
```

To test the training pipeline without downloading the dataset:

```bash
python scripts/smoke_test.py
```
