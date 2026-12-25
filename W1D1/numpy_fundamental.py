import numpy as np 

arr1 = np.array([1,2,3])
print(arr1)
print(arr1.shape)

arr2 = np.array([
    [1 ,2 ,3 ],
    [4 , 5 , 6],
    [7, 8 , 9]
])

print(arr2)
print(arr2.shape)

arr3 = np.array([
    [[10,11] , [7,9]],
    [[8,6] , [3,4]]
])

print(arr3)
print(arr3.shape)


#boradcasting in Numpy

arr1 = np.array([10,11,9])

result = arr1 + 5

print(result)

arr2 = np.array([
    [10 , 11 , 9],
    [7,11,9]
])

arr3 = [8,6,5]

print('Boardcasting')
print(arr2+arr3)


#Vectorisation in NumPy

#without
number = [10,20,30,40]
result = []

for i in number:
    result.append(i*2)

print(result)

#with

arr1 = np.array([10 , 2 ,3,4])

result = (arr1*2)

print(result)


#Matrix Multiplication 
A = np.array([
    [1 , 2],
    [3, 4],
])

B = np.array([
    [1 , 2],
    [3, 4],
])

result = np.matmul(A , B)
print(result)


#footballer_stats.csv


import pathlib as path

folder_path = path.Path(__file__).parent
csv_path = folder_path / "footballer_stats.csv"

data = np.genfromtxt(
    csv_path,
    delimiter=",",
    skip_header=1,
    usecols=(1, 2, 3, 4)
)

matches = data[:, 0]
minutes = data[:, 1]
goals = data[:, 2]
assists = data[:, 3]

print("Matches:", matches)
print("Minutes:", minutes)
print("Goals:", goals)
print("Assists:", assists)

#Mean
print("Average Goals",np.mean(goals))
print("Average Assists",np.mean(assists))

#Standard Deviation
print("Goals Standard Deviation",np.std(goals))
print("Assits Standard Deviation",np.std(assists))

corelation = np.corrcoef(minutes,goals)

print("Minutes vs Goals Corelation")
print(corelation)