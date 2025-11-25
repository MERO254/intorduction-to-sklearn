from sklearn.datasets import load_iris
import pandas as pd


#loading dataset
# data = load_iris()
#
# df = pd.DataFrame(data.data, columns=data.feature_names)
# df["targets"] = data.target
# print(df)

# my own way

df = pd.DataFrame({
    'age': [25, 30, 35, 40, 45],
    'salary': [50000, 60000, 70000, 80000, 90000],
    'experience': [2, 5, 8, 12, 15],
    'target': [0, 1, 0, 1, 1]  # What we want to predict
})

x = df.drop('target', axis = 1)
y = df['target']

print("x features")
print("="*50)
print("x\n", x)
print("="*50)
print("x shape\n",x.shape)
print("="*50)

print("y labels")
print("="*50)
print('y\n',y)
print("="*50)
print("y shape\n",y.shape)



