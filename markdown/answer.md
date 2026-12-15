# Answers

## variable
```python
x = 4
y = 7

addition = x + y
subtraction = x - y
multiplication = x * y
division = x / y

print(addition)
print(subtraction)
print(multiplication)
print(division)
```

## control
1.
```python
x = 2
y = 1
if x > y:
    print("x is greater than y")
else:
    print("y is greater than or equal to x")
```
2.
```python
a = [0, 1, 2, 3, 4]
for i in a:
    print(i)
b = ["John", "Paul", "George, H.", "Ringo", "George, M."]
for i in b:
    print(i)
```

## dict
```python
# Create a dictionary representing a person
person = {
    "name": "Alice",
    "age" :  30,
    "city": "New York"
}

# Access specific elements in the dictionary
print("Name:", person["name"])
print("Age:",  person["age"])
print("City:", person["city"])
```

## print
1.
```python
name = "John"
age = 20
print(f"My name is {name} and I am {age} years old.")
```
2.
```python
pi = 3.14159265
print(f"pi = {pi:.2f}")  # => pi = 3.14
print(f"pi = {pi:.3e}")  # => pi = 3.142e+00
```

## file
1.
```python
# Open a file in write mode ("w")
with open("example.txt", "w") as file:
    file.write("This is an example file.\n")
    file.write("Writing to a file in Python is easy!\n")
    file.write("You can write anything you want here.")
```
2.
```python
# Open the same file in read mode ("r")
with open("example.txt", "r") as file:
    content = file.read()
    print(content)
```

## function 1
```python
def say_twice(string):
    return string + string

s = say_twice("Wow")
print(s)
```

## function 2
1.
```python
# define a function
def add_numbers(a, b):
    return a + b

result = add_numbers(5, 7)
print("The sum is:", result)
```

2.
```python
def double(li):
    new_list = []
    for i in li:
        new_list.append(i*2)

    return new_list

old_list = [10, 20, 30]
new_list = double(old_list)
print(new_list)
```

## class
```python
class Car:
    def __init__(self, maker, model, year):
        self.maker = maker
        self.model = model
        self.year = year

    def display_info(self):
        print(f"Car: {self.year} {self.maker} {self.model}")

# Creating an instance of the Car class
my_car = Car("Toyota", "Corolla", 2020)

# Displaying car information
my_car.display_info()
```

## numpy
```python
import numpy as np

# Sales data for a week
sales = np.array([400, 550, 300, 650, 700, 480, 520])

# Calculate total sales for the week
total_sales = np.sum(sales)

print("Total sales for the week: ", total_sales)
```

## Plot

```python
import matplotlib.pyplot as plt
import numpy as np

x = np.linspace(-2*np.pi, 2*np.pi, 100)
y_line  = np.cos(x)
y_point = np.cos(x) + 0.5*(np.random.rand(100)-0.5)

plt.plot(x, y_line)
plt.scatter(x, y_point, color="r")
plt.xlabel("x")
plt.ylabel("f = cos(x)")
plt.show()
```

## CNN
1. The output is as follows. For example, the top-left value is (1 + 0 + 1) × 1 + (2 + 1 + 0) × 0 + (3 + 2 + 1) × (-1) = -4.
```
[[-4.  0.  4.]
 [ 0. -2.  2.]
 [ 0. -1.  1.]]
```
* It can be calculated with numpy as follows.
```python
import numpy as np

x = np.array([[1, 2, 3, 0, 1],
              [0, 1, 2, 1, 0],
              [1, 0, 1, 2, 1],
              [2, 1, 0, 1, 0],
              [0, 1, 2, 0, 1]])
kernel = np.array([[1, 0, -1],
                   [1, 0, -1],
                   [1, 0, -1]])

output = np.zeros((3, 3))
for i in range(3):
    for j in range(3):
        part = x[i:i+3, j:j+3]                # 3x3 part of the input under the kernel
        output[i, j] = np.sum(part * kernel)  # sum of the products
print(output)
```
2.
```python
def output_size(h_in, k, s, p):
    return (h_in - k + 2 * p) // s + 1

print(output_size(5, 3, 1, 0))   # 3
print(output_size(64, 4, 2, 1))  # 32
```
