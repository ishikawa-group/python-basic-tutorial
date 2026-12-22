# Numpy
## numpy
* NumPy is one of the fundamental packages for scientific computing in Python.
* It provides multi-dimensional arrays, and also mathematical functions such as linear algebra operations, the Fourier transform, and pseudo-random number generators.
* Usually, the numerical calculations in your code become faster if you use numpy.

* First, load the library.
  ```python
  import numpy as np
  ```
* `as np` is not mandatory, but it is often used.

* Then you can use the numpy array. For example, the following makes an array of two zeros.
  ```python
  import numpy as np
  a = np.zeros(2)
  print(a)
  ```

### convert list to numpy array
* A numpy array can also be made from a list. Define the list first, and then convert it with `np.array`.
  ```python
  import numpy as np
  a = [1, 2, 3, 4, 5]
  b = np.array(a)
  print(a)
  print(b)
  ```

### Array Creation
* `numpy.zeros(n)` makes an array with n zeros.
* `numpy.ones(n)` makes an array with n ones.
* `np.arange(n)` makes a sequence of numbers with n elements.

#### Linear spacing
* You can get evenly spaced numbers with the `linspace` function.
  ```python
  import numpy as np
  x = np.linspace(-10, 10, 100)  # start, end, number of points
  ```

### Random Number Generation
* `numpy.random.rand()` generates random numbers from a uniform distribution.
* `numpy.random.randn()` generates random numbers from a normal distribution.
* `numpy.random.randint()` generates random integers.

### Mathematical functions
* Several mathematical functions are available in numpy.
    * `numpy.sin()`: sine function
    * `numpy.cos()`: cosine function
    * `numpy.exp()`: exponential
    * `numpy.log()`: natural logarithm function
    * `numpy.log10()`: base 10 logarithm function
    * `numpy.pi`: $\pi = 3.141592...$

### maximum and minimum
* The maximum and minimum values in an array are easily found with the `numpy.max` and `numpy.min` functions.
* The index of the maximum or minimum value (called the max/min argument) is obtained with the `numpy.argmax` and `numpy.argmin` functions.
  ```python
  import numpy as np
  a = [1, 2, 4, 2, 1]
  b = np.array(a)
  print(np.max(b))
  print(np.argmax(b))
  ```

---

## Exercise (numpy)
* Let's say you have sales data for a week (from Monday to Sunday) represented as a NumPy array: `sales = np.array([400, 550, 300, 650, 700, 480, 420])`.
1. Calculate the total and the average of the sales for the week (hint: `np.sum` and `np.mean`).
2. Find the maximum of the sales, and print the day of the maximum (hint: `np.argmax`, and a list of the names of the days).
3. Calculate the difference of the sales of each day from the average.

[answer](./answer.md#numpy)
