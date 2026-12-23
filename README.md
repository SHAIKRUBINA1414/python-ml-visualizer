# Python ML Visualizer

A compact machine-learning project that trains an Iris flower classifier and creates an interactive 3D visualization of the data using Python, scikit-learn and Plotly.

## Features

- Stratified train/test split and a standardized logistic regression pipeline.
- Three-dimensional PCA projection with interactive rotation and hover details.
- Test accuracy, confusion matrix and explained variance exported to JSON.
- A self-contained HTML visualization that opens in a browser.

## Run locally

Use Python 3.10 or newer.

```bash
python -m venv .venv
```

Activate the environment, then install dependencies and run the project.

```bash
python -m pip install -r requirements.txt
python main.py
```

Open `results/visualization.html`. Model metrics are saved to `results/metrics.json`. Use `python main.py --output my-results` to choose another directory.

## Tests

```bash
python -m unittest test_main.py
```

## Notes

The dataset ships with scikit-learn. The classifier uses the original four measurements. PCA is used for visualization and is fitted on training data. The test split provides a small demonstration of evaluation and is unsuitable for broad performance claims.
