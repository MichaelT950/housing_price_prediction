import polars as pl
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
import matplotlib.pyplot as plt

data = pl.read_csv('src\data\zillow.csv')
features = ['area', 'rooms', 'age']

if __name__== '__main__':
    X = data.select(features)
    y = data['price']
    X_np = X.to_numpy()
    y_np = y.to_numpy()
    
    print("Hello world")