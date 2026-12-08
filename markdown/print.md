# Printing
* You can print variables etc. with `print` function. There are several ways to do printing.
  ```python
  name = "John"
  age = 20

  print("Hello my name is", name)
  print("Hello my name is %s. My age is %d." % (name, age))
  print("Hello my name is {0:s}. My age is {1:d}.".format(name, age))
  print(f"Hello my name is {name:s}. My age is {age:d}.")
  ```
* By using `format`, you can make a detailed print.
* `f"..."` is the simplified way for `"...".format`.

| symbol | type        |
| ------ | ----------- |
| d      | integer     |
| s      | string      |
| f      | float       |
| e      | exponential |

```python
a = 1.23
print(f"a = {a}")         # simplest
print(f"a = {a:.2f}")     # float with 2 decimal points
print(f"a = {a:10.5f}")   # 5 decimal points with field length of 10
print(f"a = {a:<10.5f}")  # left align
print(f"a = {a:>10.5f}")  # right align
print(f"a = {a:10.5e}")   # exponential
print(f"a = {a:+10.5e}")  # exponential with plus/minus sign
b = 2.34
print(f"a = {a}, b={b}")
```

## Exercise
1. Define the variables `name` (string) and `age` (integer), and print them in one sentence like "My name is John and I am 20 years old." using the f-string.
2. Define `pi = 3.14159265`, and print it (a) as a float with 2 decimal points and (b) in the exponential format with 3 decimal points.

<a href="./answer.md#print">answer</a>
