# Python basics

## Advantage of Python
* Interpreter: you don't need to compile. The code is executed directly.
* Easy: the grammar of Python is easy.
* Libraries: a lot of libraries are available.
* Dynamic typing: you don't need to define the types of variables, functions, etc.

## Interactive mode and script mode
* Python has two modes: the *interactive* mode and the *script* mode.
  + In the interactive mode, you start Python in the console and type the commands there one by one.
  + In the script mode, you write the commands in a file (e.g. test.py) and execute the file from the console like
  ```bash
  python test.py
  ```
* In Google Colab, you write the commands in a code cell and execute it; the result is shown below the cell. This is close to the interactive mode. We recommend executing the commands in the following pages in this way.
* On your own computer, type `python` in the terminal. Then type the commands after `>>>`.

### The difference between C++ and Python
* C++ is compiled and statically typed, and requires manual memory management. It gives high performance and control, so it is suited for applications where the speed is important.
* Python is interpreted and dynamically typed, and has automatic memory management. It puts simplicity, versatility, and fast development before performance.

## Variables and types
* Python has the following variable types.

| types   | meaning                  | example              |
| ------- | ------------------------ | -------------------- |
| int     | integer                  | 1, 2, 3              |
| float   | floating point number    | 1.2, 1.3e10, 1.4e-10 |
| str     | string                   | "hello world"        |
| bool    | boolean logical variable | True, False          |
| complex | complex number           | 1 + 2j               |

* Let's define some variables and print them with the `print` function.
  ```python
  a = 123
  b = 1.2
  c = "hello"

  print(a)
  print(b)
  print(c)
  ```
* You can also define several variables in one line, as
  ```python
  a, b = 1, 2
  print(a)
  print(b)
  ```

## comment
* A comment starts with `#`. This is a single-line comment.
* The text between two `"""` can have multiple lines. It is actually a string, but it is often used as a comment with multiple lines.
  ```python
  # this is a comment.

  """
  This
  part
  is a comment
  """
  ```

## operator
* Python has several kinds of operators.

| symbol                   | meaning                      | example                            |
| ------------------------ | ---------------------------- | ---------------------------------- |
| **Arithmetic operators** | -                            | -                                  |
| +                        | add                          | 1 + 2, "hello" + "world"           |
| -                        | subtract                     | 2 - 1                              |
| *                        | multiply                     | 10 * 10                            |
| **                       | power                        | 10 ** 2 (becomes 100)              |
| /                        | divide                       | 10/2                               |
| //                       | floor division (truncation)  | 10//3 (becomes 3, not 3.3)         |
| %                        | modulus                      | 10 % 3 (becomes 1)                 |
| **Comparison operators** | -                            | -                                  |
| ==                       | equal                        | a == 1 (returns True or False)     |
| $\gt$                    | greater than                 | a > 1                              |
| $\lt$                    | less than                    | a < 1                              |
| $\gt$=                   | greater than or equal        | a >= 1                             |
| $\lt$=                   | less than or equal           | a <= 1                             |
| **Logical operators**    | -                            | -                                  |
| and                      | logical and                  | a == 1 and b == 2                  |
| or                       | logical or                   | a == 1 or b == 2                   |
| not                      | logical not                  | not a == 1 (returns True or False) |
| **Assignment operators** | -                            | -                                  |
| +=                       | replace after addition       | a += 1 means a = a + 1             |
| -=                       | replace after subtract       | a -= 1 means a = a - 1             |
| *=                       | replace after multiplication | a *= 2 means a = a * 2             |
| /=                       | replace after division       | a /= 2 means a = a / 2             |
| %=                       | replace after modulus        | a %= 2 means a = a % 2             |
| **=                      | replace after power          | a **= 2 means a = a ** 2           |
| //=                      | replace after floor          | a //= 2 means a = a // 2           |
| &=                       | replace after bitwise and    | a &= 2 means a = a & 2             |
| |=                       | replace after bitwise or     | a |= 2 means a = a | 2             |
| **Others**               | -                            | -                                  |
| in                       | membership operator          | a in ["a", "b", "c"]               |
| is                       | identity operator            | a is None                          |

```python
a = 1
b = 2
c = a + b
d = "Hello "
e = "World"
print(c)
print(a == b)
print(d + e)
```
---

## Exercise
1. Create two variables `x = 17` and `y = 5`. Print the results of the seven arithmetic operators in the table above (`+`, `-`, `*`, `/`, `//`, `%`, `**`).
2. Check if `x` is an odd number, by printing `True` or `False` (hint: use `%` and `==`).
3. `t = 500` is a time in seconds. Convert it to minutes and seconds by using `//` and `%`, and print them (the answer is 8 minutes and 20 seconds).

[answer](./answer.md#variable)