# Library in python
* Python has many libraries that you can use for free.
* To use a library, you need to `import` it.

## Importing library
* Here is a simple example, which imports the `numpy` library.
  ```python
  import numpy

  a = numpy.zeros(10)
  ```
* You can give a short name to the library with `as`.
  ```python
  import numpy as np

  a = np.zeros(10)
  ```

## pip
* If a library you want to use is not installed, install it using `pip`, which is a package manager.
* Any package in PyPI (https://pypi.org/) is available.
* In Google Colab, major libraries are already installed. To install other libraries, put `!` before the command, like
  ```bash
  !pip install numpy
  ```
* On your own computer, run the command in the terminal, that is, **outside** the Python interpreter or script.
  ```bash
  pip install numpy
  ```
* To update a library, add `--upgrade`.
  ```bash
  pip install numpy --upgrade
  ```

## os module (file and directory operations)
* The `os` module provides functions to work with the operating system.
  ```python
  import os

  # Get current working directory
  cwd = os.getcwd()

  # Join path components
  path = os.path.join("data", "images", "photo.jpg")

  # Get file extension
  name, ext = os.path.splitext("photo.jpg")
  print(ext)  # => .jpg

  # Get absolute path
  abs_path = os.path.abspath("data")
  ```

* `os.walk` goes through all directories and files recursively:
  ```python
  import os

  for dirpath, dirnames, filenames in os.walk("data"):
      for filename in filenames:
          full_path = os.path.join(dirpath, filename)
          print(full_path)
  ```
* This is useful for finding all the files in a directory tree.
