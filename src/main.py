"""Compares the models, saves the best one, and saves plots."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
from sklearn.model_selection import cross_val_predict

from dataset import DUMMY_DATA_PATH, load_csv
from model import FOLDS, MODEL_PATH, build_models, cross_validate_model, save_model
from schema import FEATURES, TARGET

OUTPUT_DIR = Path(__file__).resolve().parent / 'output'


def plot_actual_vs_predicted(y, predictions, output_dir):
    fig, axes = plt.subplots(1, len(predictions), figsize=(12, 5))
    for ax, (name, preds) in zip(axes, predictions.items()):
        ax.scatter(y, preds, alpha=0.5)
        lims = [min(y.min(), preds.min()), max(y.max(), preds.max())]
        ax.plot(lims, lims, 'r--', lw=1.5)
        ax.set_xlabel('Actual Price')
        ax.set_ylabel('Predicted Price')
        ax.set_title(f'{name}: Actual vs Predicted')
    fig.tight_layout()
    fig.savefig(output_dir / 'actual_vs_predicted.png')


def plot_feature_importance(forest, output_dir):
    # Each ZIP code is its own model input, so add them up into one bar.
    encoder, regressor = forest[0], forest[-1]
    totals = dict.fromkeys(FEATURES, 0.0)
    for encoded, importance in zip(encoder.get_feature_names_out(), regressor.feature_importances_):
        column = encoded.split('__', 1)[1]
        totals[next(f for f in FEATURES if column.startswith(f))] += importance

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.barh(list(totals), list(totals.values()))
    ax.set_xlabel('Importance')
    ax.set_title('Random Forest Feature Importance')
    fig.tight_layout()
    fig.savefig(output_dir / 'feature_importance.png')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=DUMMY_DATA_PATH, help='CSV file to train on')
    parser.add_argument('--show', action='store_true', help='also open the plots in windows')
    args = parser.parse_args()

    data = load_csv(args.data)
    X, y = data.select(FEATURES), data[TARGET].to_numpy()
    models = build_models()

    print(f'{FOLDS.get_n_splits()}-fold cross-validation on {len(data)} houses from {args.data.name}')
    average_rmse = {}
    for name, model in models.items():
        rmse, r2 = cross_validate_model(model, X, y)
        average_rmse[name] = rmse.mean()
        print(f'\n{name}')
        print(f'  RMSE: ${rmse.mean():,.0f} (+/- {rmse.std():,.0f} between folds)')
        print(f'  R2:   {r2.mean():.3f} (+/- {r2.std():.3f} between folds)')

    # Each prediction plotted comes from a model that never saw that house.
    predictions = {name: cross_val_predict(model, X, y, cv=FOLDS) for name, model in models.items()}

    for model in models.values():
        model.fit(X, y)
    best = min(average_rmse, key=average_rmse.get)
    save_model(best, models[best], X)
    print(f'\nSaved {best} (lowest RMSE) to {MODEL_PATH}')

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    plot_actual_vs_predicted(y, predictions, OUTPUT_DIR)
    plot_feature_importance(models['Random Forest'], OUTPUT_DIR)
    print(f'Saved plots to {OUTPUT_DIR}')
    if args.show:
        plt.show()


if __name__ == '__main__':
    main()
