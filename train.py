import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
import pickle

df = pd.read_csv('dataset.csv')
X = df[['air_temp','process_temp','rpm','torque','tool_wear']]
y = df['failure']

X_train,X_test,y_train,y_test = train_test_split(X,y,test_size=0.2,random_state=42)
model = RandomForestClassifier().fit(X_train,y_train)

with open('model.pkl','wb') as f:
    pickle.dump(model,f)

print("Model trained!")