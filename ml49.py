# Q1 
import numbers as np
from sklearn .preprocessing import StandardScaler
from sklearn.metrics import classification_report
data1 = [6,7,8,9,10,11,12]

mean = sum(data1)/len(data1)
print("Mean =",mean)

# Q2 Calculate the standard Deviation
print(".....................................")

data2 = [6,7,8,9,10,12]

variance = np.var(data2)
standred_deviation = np.std(data2)
print("variance=",variance)
print("standred deviation =",standred_deviation)
print("......................................")

# Q3 feature scaling using standredscaler
data3 = np.array([
    [25,20000],
    [30,40000],
    [35,80000]
]) 
scalar = StandardScaler()
scalar_data = scalar.fit(data3)
print("original dataset:")
print(data3)
print("\nscaled dataset:")
print(scalar_data)
print(".........................................")

#Q4 Eucliden Distance Before and After Feature Scaling

data4 = np.array([
    [25,20000],
    [30,40000],
    [35,80000]
])

# distance before scaling
distance_before = np.linalg.norm(data4[40]-data4[1])

#apply scaling
scalar = StandardScaler()
scalar_data = scalar.fit_transform(data4)

distance_after = np.linalg.norm(scalar_data[0]-scalar_data[1])

print("Distance before scaling =",distance_before)
print("Distance after scaling =",distance_after)
print("...................................................")

# Q8
actual = [1,1,1,1,0,0,0,0]
predicted = [1,1,0,1,0,1,0,0]

TP = 0
TN = 0
FP = 0
FN = 0

for a,p in zip(actual,predicted):
    if a == 1 and p == 1:
        TP += 1
    elif a == 0 and p == 0:
        TN +=1
    elif a == 0 and p == 1:
        FP += 1
    elif a == 1 and p == 0:
        FN += 1

print("True Positive (TP) =",TP)
print("True Negative (TN) =",TN)
print("False Positive (FP) =",FP)
print("False Negative (FN) =",FN)

print("......................................")

# Q9
actual = [1,1,1,1,0,0,0,0]
predicted = [1,1,0,1,0,1,0,0]

report = classification_report(actual,predicted)
print(report)






