# Answers

## variable
1.
```python
x = 17
y = 5

print(x + y)   # 22
print(x - y)   # 12
print(x * y)   # 85
print(x / y)   # 3.4
print(x // y)  # 3
print(x % y)   # 2
print(x ** y)  # 1419857
```
2.
```python
x = 17
print(x % 2 == 1)  # True (the remainder of the division by 2 is 1)
```
3.
```python
t = 500
minutes = t // 60
seconds = t % 60

print(minutes)  # 8
print(seconds)  # 20
```

## control
1.
```python
x = 2
y = 1
if x > y:
    print("x is greater than y")
elif x == y:
    print("x is equal to y")
else:
    print("x is less than y")
```
2.
```python
a = [3, 8, 5, 12, 7]
total = 0
for i in a:
    if i % 2 == 0:
        print(i)  # 8 and 12 are printed
    total += i
print(total)  # 35
```
3.
```python
n = 0
total = 0
while total <= 100:
    n = n + 1
    total = total + n
print(n)      # 14
print(total)  # 105
```

## dict
1.
```python
a = [3, 1, 4, 1, 5]
print(len(a))  # 5
print(a[2])    # 4 (the index starts with zero)

a.append(9)
print(a[:3])   # [3, 1, 4]
```
2.
```python
# Create a dictionary representing a person
person = {
    "name": "Alice",
    "age" :  30,
    "city": "New York"
}
print("Name:", person["name"])

# Add a new pair
person.update({"hobby": "tennis"})

# Print all the keys and values
for key, value in person.items():
    print(key, ":", value)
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
print(f"pi = {pi:.2f}")     # => pi = 3.14
print(f"pi = {pi:.3e}")     # => pi = 3.142e+00
print(f"pi = {pi:>12.4f}")  # => pi =       3.1416
```
3.
```python
for i in [1, 2, 3, 4, 5]:
    print(f"{i:d} {i ** 0.5:8.3f}")
```

## file
1.
```python
# Open a file in write mode ("w")
with open("example.txt", "w") as f:
    f.write("This is an example file.\n")
    f.write("Writing to a file in Python is easy!\n")
    f.write("You can write anything you want here.\n")
```
2.
```python
# Open the same file in append mode ("a")
with open("example.txt", "a") as f:
    f.write("This line is added later.\n")
```
3.
```python
# Open the same file in read mode ("r")
with open("example.txt", "r") as f:
    for i, line in enumerate(f):
        line = line.strip()
        print(f"{i + 1}: {line}")
```

## function 1
```python
def connect(strings):
    result = ""
    for s in strings:
        result += s
    return result

s = connect(["ab", "cd", "ef"])
print(s)  # abcdef
```

## function 2
1.
```python
# define a function with two return-values
def sum_and_product(a, b):
    return a + b, a * b

s, p = sum_and_product(5, 7)
print("The sum is:", s)      # 12
print("The product is:", p)  # 35
```

2.
```python
def multiply(li, factor=2):
    new_list = []
    for i in li:
        new_list.append(i * factor)

    return new_list

old_list = [10, 20, 30]
print(multiply(old_list))     # [20, 40, 60]
print(multiply(old_list, 3))  # [30, 60, 90]
```

## class
```python
class Car:
    def __init__(self, maker, model, year):
        self.maker = maker
        self.model = model
        self.year = year
        self.mileage = 0

    def drive(self, distance):
        self.mileage += distance

    def display_info(self):
        print(f"Car: {self.year} {self.maker} {self.model}, {self.mileage} km")

# Creating two instances of the Car class
car1 = Car("Toyota", "Corolla", 2020)
car2 = Car("Honda", "Civic", 2023)

# Only car1 runs
car1.drive(100)
car1.drive(50)

# Displaying car information
car1.display_info()  # Car: 2020 Toyota Corolla, 150 km
car2.display_info()  # Car: 2023 Honda Civic, 0 km
```
* The mileage of `car2` is still 0, because each instance has its own attributes.

## numpy
```python
import numpy as np

# Sales data for a week
sales = np.array([400, 550, 300, 650, 700, 480, 420])
days = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]

# 1. Total and average
total = np.sum(sales)
average = np.mean(sales)
print("Total sales for the week:", total)  # 3500
print("Average sales:", average)           # 500.0

# 2. Maximum and its day
print("Maximum sales:", np.max(sales))                # 700
print("Day of the maximum:", days[np.argmax(sales)])  # Fri

# 3. Difference from the average (all the elements are calculated at once)
print(sales - average)  # [-100.   50. -200.  150.  200.  -20.  -80.]
```

## Plot

```python
import matplotlib.pyplot as plt
import numpy as np

x = np.linspace(-2*np.pi, 2*np.pi, 100)
y_cos   = np.cos(x)
y_point = np.cos(x) + 0.5*(np.random.rand(100)-0.5)
y_sin   = np.sin(x)

plt.plot(x, y_cos)
plt.scatter(x, y_point, color="r")
plt.plot(x, y_sin)
plt.ylim([-2, 2])
plt.xticks(np.arange(-2*np.pi, 2*np.pi+0.1, np.pi))
plt.xlabel("x")
plt.ylabel("y")
plt.show()
```

## CNN
1. The output is as follows. For example, the top-left value is (1 + 0 + 1) × 1 + (2 + 1 + 0) × 0 + (3 + 2 + 1) × (-1) = -4.
```
[[-4.  0.  4.]
 [ 0. -2.  2.]
 [ 0. -1.  1.]]
```
2. The output is as follows. These are the four corners of the output of the exercise 1, because the kernel skips every other position.
```
[[-4.  4.]
 [ 0.  1.]]
```
* They can be calculated with numpy as follows.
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

def convolution(x, kernel, stride):
    size = (5 - 3) // stride + 1  # output size
    output = np.zeros((size, size))
    for i in range(size):
        for j in range(size):
            top, left = i * stride, j * stride
            part = x[top:top+3, left:left+3]      # 3x3 part under the kernel
            output[i, j] = np.sum(part * kernel)  # sum of the products
    return output

print(convolution(x, kernel, stride=1))  # exercise 1
print(convolution(x, kernel, stride=2))  # exercise 2
```
3. The sizes are 2 and 32. When the convolution is applied three times, the size becomes 64 → 32 → 16 → 8.
```python
def output_size(h_in, k, s, p):
    return (h_in - k + 2 * p) // s + 1

print(output_size(5, 3, 2, 0))   # 2
print(output_size(64, 4, 2, 1))  # 32

h = 64
for i in range(3):
    h = output_size(h, 4, 2, 1)
    print(h)  # 32, 16, 8
```
4. $P = 2$. When $S = 1$, the formula is $H_{out} = H_{in} - K + 2P + 1$, so $H_{out} = H_{in}$ when $2P = K - 1 = 4$.
