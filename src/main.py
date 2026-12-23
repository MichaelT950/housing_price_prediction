"""Compares the models, saves the best one, and saves plots."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt

from dataset import SALES_PATH, load_csv
from model import FOLDS, FOREST, MODEL_PATH, build_models, predict_unseen, save_model, score
from schema import FEATURES, TARGET

OUTPUT_DIR = Path(__file__).resolve().parent / 'output'


def plot_actual_vs_predicted(y, predictions, output_dir):
    fig, axes = plt.subplots(1, len(predictions), figsize=(12, 5))
    for ax, (name, preds) in zip(axes, predictions.items()):
        ax.scatter(y, preds, s=8, alpha=0.1)
        lims = [min(y.min(), preds.min()), max(y.max(), preds.max())]
        ax.plot(lims, lims, 'r--', lw=1.5)
        ax.set_xscale('log')
        ax.set_yscale('log')
        ax.set_xlabel('Actual Price')
        ax.set_ylabel('Predicted Price')
        ax.set_title(f'{name}: Actual vs Predicted')
    fig.tight_layout()
    fig.savefig(output_dir / 'actual_vs_predicted.png')


def plot_feature_importance(forest, output_dir):
    encoder, regressor = forest.regressor_[0], forest.regressor_[-1]
    names = [name.split('__', 1)[1] for name in encoder.get_feature_names_out()]
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.barh(names, regressor.feature_importances_)
    ax.set_xlabel('Importance')
    ax.set_title('Random Forest Feature Importance')
    fig.tight_layout()
    fig.savefig(output_dir / 'feature_importance.png')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=SALES_PATH, help='CSV file to train on')
    parser.add_argument('--show', action='store_true', help='also open the plots in windows')
    args = parser.parse_args()

    data = load_csv(args.data)
    X, y = data.select(FEATURES), data[TARGET].to_numpy()
    models = build_models()

    print(f'{FOLDS.get_n_splits()}-fold cross-validation on {len(data):,} sales from {args.data.name}')
    predictions, typical_error = {}, {}
    for name, model in models.items():
        predictions[name] = predict_unseen(model, X, y)
        result = score(y, predictions[name])
        typical_error[name] = result['typical_error']
        print(f'\n{name}')
        print(f"  Typical error: {result['typical_error']:.1%}")
        print(f"  Within 20%:    {result['within_20_percent']:.0%} of sales")
        print(f"  R2:            {result['r2']:.3f}")
        model.fit(X, y)

    best = min(typical_error, key=typical_error.get)
    save_model(best, models[best], X)
    print(f'\nSaved {best} (lowest typical error) to {MODEL_PATH}')

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    plot_actual_vs_predicted(y, predictions, OUTPUT_DIR)
    plot_feature_importance(models[FOREST], OUTPUT_DIR)
    print(f'Saved plots to {OUTPUT_DIR}')
    if args.show:
        plt.show()


if __name__ == '__main__':
    main()
