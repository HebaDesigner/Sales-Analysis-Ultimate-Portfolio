from sklearn.linear_model import LinearRegression
import pandas as pd

df = pd.read_csv('../data/sales_data.csv')

X = df[['quantity']]
y = df['sales']

model = LinearRegression()
model.fit(X, y)

prediction = model.predict([[4]])

print(prediction)
