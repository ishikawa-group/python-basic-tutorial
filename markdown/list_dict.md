# List, tuple and dict
* *list* and *tuple* are popular types in Python. They treat a set of variables together.

## list
* A set of variables can be stored in a *list*.
  ```python
  number_list  = [1, 2, 3]
  string_list = ["A", "B", "Three"]
  ```
* Each element in the list can be accessed with its *index*.
  ```python
  number_list[0]  # => 1
  number_list[0] = 0  # replacing the element
  ```
* Note that **in Python, the index starts with zero (not one)**: `list[0]` is the first element and `list[1]` is the second element.
* You can get the length of the list with the `len` function.
  ```python
  a = [1, 2, 3]
  len(a)
  ```
* You can combine lists with `+`, as
  ```python
  [0, 1, 2] + [3, 4]  # => [0, 1, 2, 3, 4]
  ```
* Multiplication is also possible. It repeats the list.
  ```python
  a = [0] * 10  # => [0, 0, 0, ..., 0]
  ```
* `append` adds an element to the end of the list.
  ```python
  a = [0, 1]
  a.append(2)
  a  # => [0, 1, 2]
  ```
* `remove` deletes an element from the list.
  ```python
  a = [0, 1]
  a.remove(0)
  print(a)
  ```
* `extend` adds another list to the list itself. With `+`, you need to store the result in a different list.
  ```python
  a = [0, 1]
  b = [2, 3]
  c = a + b    # need to store in the different list
  a.extend(b)  # a is extended
  print(a)
  print(c)
  ```

### Index slicing
* You can take a part of the list as follows: `x[start=0 : stop=size : step=1]` (the values shown are the defaults).
* This is called *slicing*. In the script, you write it like
  ```python
  a = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]
  print(a[:])    # all elements
  print(a[0:9])  # index 0 to 8 (not 9!)
  print(a[:5])   # index 0 to 4
  print(a[4:])   # index 4 to the last
  print(a[::2])  # every second element
  ```

## Tuple
* A *tuple* is similar to a list, but it treats a data set in a different way.
  ```python
  a = (0, 1, 2)
  ```
* The biggest difference is that **you cannot replace an element in a tuple afterward**.
  ```python
  a = (0, 1, 2)
  a[0] = 10  # => error
  ```

## set
* A `set` is a collection of unique elements (no duplicates).
  ```python
  s = {1, 2, 3}
  s = {"apple", "banana", "orange"}
  ```
* You can check if an element is in a set with `in`:
  ```python
  fruits = {"apple", "banana", "orange"}
  if "apple" in fruits:
      print("Found!")
  ```
* So sets are useful for fast membership checking:
  ```python
  valid_extensions = {".png", ".jpg", ".jpeg"}
  ext = ".png"
  if ext in valid_extensions:
      print("Valid image file")
  ```

## dict
* A `dict` is a special type that stores pairs of a *key* and a *value*.
* The key and the value are separated with a colon (`:`).
  ```python
  d = {"Apple": 100}
  ```
* Here "Apple" is the key and 100 is the value. You can access the value by specifying the key.
  ```python
  d = {"Apple": 100, "Orange": 120}
  print(d["Orange"])
  ```
* You can add a key-value pair to the dict with `|` or the `update` function.
  ```python
  a = {"Apple": 100}
  b = {"Banana": 200}
  c = a | b
  print(c)
  ```
  or
  ```python
  d = {"Apple": 100}
  d.update({"Banana": 200})
  print(d)
  ```
* To loop over a dict, use `items`. It gives the key and the value of each pair.
  ```python
  d = {"Apple": 120, "Orange": 110, "Banana": 200}
  for i, j in d.items():
      print(i, "is", j, "Yen.")
  ```

## Exercise
1. Create the list `a = [3, 1, 4, 1, 5]`. Print its length and its third element. Then append `9` to it, and print the first three elements by slicing.
2. Create a dictionary representing a person's information (name, age, city), and print the name. Then add a new pair (e.g. the key `"hobby"`) with `update`, and print all the keys and values with a `for` loop.

[answer](./answer.md#dict)
