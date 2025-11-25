from sklearn.model_selection import train_test_split
import numpy as np


data = {
    "name": ["elvis", "john", "sarah", "mike", "emma", "david", "lisa", "alex", "olivia", "ryan"],
    "age": [20, 30, 25, 35, 28, 32, 27, 29, 31, 26],
    "salary": [12000, 50000, 35000, 60000, 42000, 55000, 38000, 45000, 52000, 33000],
    "city": ["new york", "los angeles", "chicago", "houston", "phoenix",
             "philadelphia", "san antonio", "san diego", "dallas", "san jose"]
}


#reshape changes it to 2d    ,
x =  np.array(data["age"]).reshape(-1,1)
y =  np.array(data["salary"])

X_train, X_test, Y_train,Y_test = train_test_split(x,y, test_size = 0.2, random_state=42)

print("Train X:\n", X_train)
print("Train y:\n", Y_train)
print("Test X:\n", X_test)
print("Test y:\n", Y_test)