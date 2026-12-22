# File
* In this lecture, we learn how to treat files in Python.

* To access a file from Python code, use the `open` function. When you open a file, you need to specify the *mode*.

| letter | meaning             |
| ------ | ------------------- |
| r      | read (default)      |
| w      | write               |
| a      | append              |

* You can also choose the *text* or *binary* mode by adding `t` or `b` after `r`, `w`, or `a`. The text mode is used by default.

## open
* First, you need to open the file.
  ```python
  f = open("filename.txt", "w")  # write (the file is made when it does not exist)
  f = open("filename.txt", "a")  # append
  f = open("filename.txt", "r")  # read (the file must exist)
  ```

## write
* You can write to the file with the `write` function.
  ```python
  f = open("test.txt", "w")
  f.write("The first line.\n")
  f.write("The second line.\n")
  f.close()
  ```
* `\n` means the end of the line (line break).
* Note that the `w` mode will **overwrite** the file. If you want to append to a file, use the append mode `a`.

## read
* To read the file, you can use the `read` function. Here we read `test.txt` written above.
  ```python
  f = open("test.txt", "r")
  lines = f.read()
  print(lines)
  f.close()
  ```
* However, `read` gives the whole file as one string. So it is not very useful for a file with multiple lines (which is usual).
* Instead, use `readlines`.
  ```python
  f = open("test.txt", "r")
  lines = f.readlines()
  print(lines)  # ['The first line.\n', 'The second line.\n']
  f.close()
  ```
* This gives a *list of strings*: each line of the file is one string.

## close
* After accessing the file, you should close it.
  ```python
  f = open("filename.txt", "w")
  f.close()
  ```

## with (context manager)
* You can also open the file with the `with` statement. In this way, you can omit closing the file.
  ```python
  with open("test.txt", "w") as f:
      f.write("Some string\n")
  ```
* The following reads a text file line by line.
  ```python
  with open("test.txt", "r") as f:
      for line in f:
          line = line.strip()
          print(line)
  ```
* `strip` is a function that removes the spaces and the line break characters at both ends of a string.

* The `with` statement works with any "context manager", that is, something that needs setup and cleanup. For example, in PyTorch:
  ```python
  import torch
  from torch import nn

  model = nn.Linear(2, 1)          # a small model, as an example
  x = torch.tensor([[1.0, 2.0]])

  # Disable gradient computation during inference
  with torch.no_grad():
      output = model(x)
  print(output)
  ```

---

## Exercise: Writing and Reading from a File
1. Create a new text file and write three lines to it using Python.
2. Open the same file in the append mode, and add one more line to it.
3. Read the file, and print each line with its line number, like `1: The first line.` (hint: `enumerate` and `strip`).

[answer](./answer.md#file)
