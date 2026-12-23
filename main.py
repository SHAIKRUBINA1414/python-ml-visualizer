"""Train a classifier and generate an interactive 3D view of its results."""
import argparse
import json
from pathlib import Path

import numpy as np
import plotly.express as px
import pandas as pd
from sklearn.datasets import load_iris
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def analyze():
    """Fit preprocessing and a classifier on the training split only."""
    data = load_iris()
    x_train, x_test, y_train, y_test = train_test_split(
        data.data, data.target, test_size=0.25, random_state=42, stratify=data.target
    )
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=500))
    model.fit(x_train, y_train)
    predictions = model.predict(x_test)
    scaler = StandardScaler().fit(x_train)
    pca = PCA(n_components=3).fit(scaler.transform(x_train))
    features = np.vstack([x_train, x_test])
    labels = np.concatenate([y_train, y_test])
    predicted = model.predict(features)
    coordinates = pca.transform(scaler.transform(features))
    frame = pd.DataFrame(coordinates, columns=['PC1', 'PC2', 'PC3'])
    frame['Actual class'] = data.target_names[labels]
    frame['Predicted class'] = data.target_names[predicted]
    frame['Split'] = ['Train'] * len(x_train) + ['Test'] * len(x_test)
    metrics = {
        'test_accuracy': float(accuracy_score(y_test, predictions)),
        'test_samples': len(y_test),
        'classes': data.target_names.tolist(),
        'confusion_matrix': confusion_matrix(y_test, predictions, labels=[0, 1, 2]).tolist(),
        'explained_variance_ratio': pca.explained_variance_ratio_.tolist(),
    }
    return frame, metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=Path('results'))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    frame, metrics = analyze()
    figure = px.scatter_3d(
        frame, x='PC1', y='PC2', z='PC3', color='Actual class', symbol='Split',
        hover_data=['Predicted class'], title='Iris classification · PCA view',
        color_discrete_sequence=['#d88fb8', '#9976d2', '#58afa9'],
        template='plotly_white',
    )
    figure.update_traces(marker={'size': 5, 'opacity': 0.85})
    figure.update_layout(paper_bgcolor='#f7f3fb', scene={'bgcolor': '#f7f3fb'})
    figure.write_html(args.output / 'visualization.html', include_plotlyjs=True)
    (args.output / 'metrics.json').write_text(json.dumps(metrics, indent=2), encoding='utf-8')
    print(f"Test accuracy: {metrics['test_accuracy']:.1%}")
    print(f"Open {args.output / 'visualization.html'} to explore the chart.")


if __name__ == '__main__':
    main()
