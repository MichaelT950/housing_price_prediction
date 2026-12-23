import os
import numpy as np
import polars as pl
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

DATA_PATH = 'src/data/dummydata.csv'
OUTPUT_DIR = 'src/output'
FEATURES = ['area', 'rooms', 'age']
TARGET = 'price'
RANDOM_STATE = 42


def load_data(path):
    data = pl.read_csv(path)
    X = data.select(FEATURES).to_numpy()
    y = data[TARGET].to_numpy()
    return X, y


def evaluate(name, y_test, y_pred):
    mse = mean_squared_error(y_test, y_pred)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_test, y_pred)
    print(f"\n{name}")
    print(f"  MSE:  {mse:,.2f}")
    print(f"  RMSE: {rmse:,.2f}")
    print(f"  R²:   {r2:.4f}")
    return mse, rmse, r2


def plot_results(y_test, lr_pred, rf_pred, rf_model, output_dir):
    os.makedirs(output_dir, exist_ok=True)

    # Actual vs Predicted
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for ax, preds, title in zip(axes, [lr_pred, rf_pred], ['Linear Regression', 'Random Forest']):
        ax.scatter(y_test, preds, alpha=0.7)
        lims = [min(y_test.min(), preds.min()), max(y_test.max(), preds.max())]
        ax.plot(lims, lims, 'r--', lw=1.5)
        ax.set_xlabel('Actual Price')
        ax.set_ylabel('Predicted Price')
        ax.set_title(f'{title}: Actual vs Predicted')
    plt.tight_layout()
    fig.savefig(os.path.join(output_dir, 'actual_vs_predicted.png'))
    plt.show()

    # Feature importance (Random Forest)
    fig2, ax2 = plt.subplots(figsize=(6, 4))
    importances = rf_model.feature_importances_
    ax2.barh(FEATURES, importances)
    ax2.set_xlabel('Importance')
    ax2.set_title('Random Forest Feature Importance')
    plt.tight_layout()
    fig2.savefig(os.path.join(output_dir, 'feature_importance.png'))
    plt.show()

    print(f"\nPlots saved to '{output_dir}/'")


if __name__ == '__main__':
    X, y = load_data(DATA_PATH)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE
    )

    lr = LinearRegression()
    lr.fit(X_train, y_train)
    lr_pred = lr.predict(X_test)

    rf = RandomForestRegressor(n_estimators=100, random_state=RANDOM_STATE)
    rf.fit(X_train, y_train)
    rf_pred = rf.predict(X_test)

    print("=" * 40)
    print("Model Comparison")
    print("=" * 40)
    evaluate('Linear Regression', y_test, lr_pred)
    evaluate('Random Forest', y_test, rf_pred)

    plot_results(y_test, lr_pred, rf_pred, rf, OUTPUT_DIR)
