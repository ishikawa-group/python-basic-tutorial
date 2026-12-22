# Printing
* You can print variables and other values with the `print` function. There are several ways to print.
  ```python
  name = "John"
  age = 20

  print("Hello my name is", name)
  print("Hello my name is %s. My age is %d." % (name, age))
  print("Hello my name is {0:s}. My age is {1:d}.".format(name, age))
  print(f"Hello my name is {name:s}. My age is {age:d}.")
  ```
* With `format`, you can control the details of the printing.
* `f"..."` (called the f-string) is a simpler way to write `"...".format`. The following symbols specify the type.

| symbol | type        |
| ------ | ----------- |
| d      | integer     |
| s      | string      |
| f      | float       |
| e      | exponential |

```python
a = 1.23
print(f"a = {a}")         # simplest
print(f"a = {a:.2f}")     # float with 2 decimal places
print(f"a = {a:10.5f}")   # 5 decimal places with field length of 10
print(f"a = {a:<10.5f}")  # left align
print(f"a = {a:>10.5f}")  # right align
print(f"a = {a:10.5e}")   # exponential
print(f"a = {a:+10.5e}")  # exponential with plus/minus sign
b = 2.34
print(f"a = {a}, b={b}")
```

## Exercise
1. Define the variables `name` (string) and `age` (integer), and print them in one sentence like "My name is John and I am 20 years old." using the f-string.
2. Define `pi = 3.14159265`, and print it (a) as a float with 2 decimal places, (b) in the exponential format with 3 decimal places, and (c) as a float with 4 decimal places, right aligned in the field length of 12.
3. With a `for` loop, print `i` and its square root `i ** 0.5` for `i` = 1, 2, ..., 5, in one line each. Print the square root with 3 decimal places in the field length of 8, like the following.

```
1    1.000
2    1.414
3    1.732
4    2.000
5    2.236
```

[answer](./answer.md#print)
