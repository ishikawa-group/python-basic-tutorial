## variable
<p id="variable"></p>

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
<p id="control"></p>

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
<p id="dict"></p>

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
<p id="print"></p>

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
<p id="file"></p>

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
<p id="function1"></p>

```python
def say_twice(string):
    return string + string

s = say_twice("Wow")
print(s)
```

## function 2
<p id="function2"></p>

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
<p id="class"></p>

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
<p id="numpy"></p>

```python
import numpy as np

# Sales data for a week
sales = np.array([400, 550, 300, 650, 700, 480, 520])

# Calculate total sales for the week
total_sales = np.sum(sales)

print("Total sales for the week: ", total_sales)
```

## Plot

<p id="plot"></p>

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
