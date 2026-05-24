import pandas as pd
from sklearn.neighbors import KNeighborsRegressor
from sklearn.metrics import mean_squared_error
import matplotlib.pyplot as plt
import math

data=pd.read_csv("KNN_Dataset.csv")
x=data[["Temperature"]]
y=data[["Fuel_Consumption"]]

plt.scatter(x,y)
plt.xlabel("Temperature")
plt.ylabel("Fuel Consumption")
plt.plot(x,y,color="green")
plt.show()

model=KNeighborsRegressor(n_neighbors=3)
model.fit(x,y)
predictions=model.predict(x)
mse=mean_squared_error(y,predictions)
rmse=math.sqrt(mse)
print("root mean squared error:",rmse)

temp=int(input("Enter the temperature:"))
predicted_fuel_consumption=model.predict([[temp]])
print("Predicted Fuel Consumption:",predicted_fuel_consumption[0][0])