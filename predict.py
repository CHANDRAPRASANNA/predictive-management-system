import pickle

with open('model.pkl','rb') as f:
    model = pickle.load(f)

vals=[]
for q in ['air_temp','process_temp','rpm','torque','tool_wear']:
    vals.append(float(input(f"{q}: ")))

pred=model.predict([vals])[0]
print("Failure" if pred==1 else "OK")