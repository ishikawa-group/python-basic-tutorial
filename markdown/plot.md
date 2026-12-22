# Making a plot in Python
* In this lecture, we learn how to make a plot with Python, using the *Matplotlib* library.
* *Matplotlib* is the scientific plotting library in Python. It provides functions to make line charts, histograms, scatter plots, and so on.

## matplotlib
* First, load the library.
  ```python
  import matplotlib.pyplot as plt
  ```

### Basic line plot
* Here is the basic usage of matplotlib. It makes a line plot.
  ```python
  import matplotlib.pyplot as plt
  import numpy as np

  x = np.linspace(-2*np.pi, 2*np.pi, 100)
  y = np.cos(x)

  plt.plot(x,y)
  plt.xlabel("x")
  plt.ylabel("f = cos(x)")
  plt.show()
  ```
* Do not forget to call the `show` function. In a script, the plot is made but not shown without it. (In Google Colab, the plot is shown even without it.)

### Scatter plot
* By changing `plot` to `scatter`, you can make a scatter plot.
  ```python
  import matplotlib.pyplot as plt
  import numpy as np

  x = np.linspace(-2*np.pi, 2*np.pi, 100)
  y = np.cos(x)

  plt.scatter(x,y)
  plt.xlabel("x")
  plt.ylabel("f = cos(x)")
  plt.show()
  ```

### Setting limits
* The range of the plot can be set as follows.
  ```python
  plt.xlim([-2, 2])
  plt.ylim([0, 10])
  ```

### Setting labels
* The labels of the x- and y-axes are set as follows.
  ```python
  plt.xlabel("xlabel")
  plt.ylabel("ylabel")
  ```

### Setting ticks
* The ticks can be set as follows.
  ```python
  plt.xticks(np.arange(0, 2+0.1, 0.5))
  ```

---

## Exercise
* Plot these three data in one figure for $-2\pi \le x \le 2\pi$.
1. $y = \cos(x)$ (line)
2. $y = \cos(x) + 0.5(r - 0.5)$ where $r$ is the random number of $r \in [0, 1]$ (scatter)
3. $y = \sin(x)$ (line)
* Then set the range of the y-axis to $[-2, 2]$, and set the ticks of the x-axis to every $\pi$ ($-2\pi, -\pi, 0, \pi, 2\pi$).

[answer](./answer.md#plot)

---

## Figure and Axes
* In matplotlib, there are two ways to make plots.
* One way is to use `plt.plot()`, which is shown above. This way is similar to MATLAB (the name Matplotlib comes from MATLAB).
* The other way is to use the `Figure` and `Axes` objects. `Figure` controls the figure part, and `Axes` controls the axes part of each figure.
* This way is more advanced, but I recommend using it because it gives finer control of the figure.

### Example
```python
import numpy as np
import matplotlib.pyplot as plt

x = np.linspace(0, 4*np.pi, 100)
y = np.sin(x)

fig, ax = plt.subplots()

ax.plot(x, y)
plt.show()
```

### Setting limits
```python
ax.set_xlim([0, 1])
ax.set_ylim([0, 1])
```
### Setting labels
```python
ax.set_xlabel("x")
ax.set_ylabel("y = sin(x)")
ax.set_title("sine curve")
```

### Bar plot
```python
import numpy as np
import matplotlib.pyplot as plt

x = np.arange(1, 6)
y = np.array([83, 32, 54, 22, 78])

fig, ax = plt.subplots()
ax.bar(x, y)

plt.show()
```

### Histogram
```python
import numpy as np
import matplotlib.pyplot as plt

values = 10.0 * np.random.randn(100) + 100

fig, ax = plt.subplots()
ax.hist(values, bins=10, ec="k")

plt.show()
```

### Displaying image
* Put an image file named `image.jpg` in the current directory first. In Google Colab, upload it by drag and drop to the file panel (see [Environment setup](./setup.md)).

```python
import matplotlib.pyplot as plt

img = plt.imread("image.jpg")
fig, ax = plt.subplots()
ax.imshow(img)

plt.show()
```

### Figure configuration

```python
import numpy as np
import matplotlib.pyplot as plt

# setting font family ("serif", "sans-serif", "monospace", or the name of a font installed)
plt.rcParams["font.family"] = "serif"

x = np.linspace(0, 4*np.pi, 100)
y = np.sin(x)

# controling the figure size and dpi
fig, ax = plt.subplots(figsize=(10, 6), dpi=120)

ax.plot(x, y)

# set x and y labels
ax.set_xlabel("x-axis", fontsize=16)
ax.set_ylabel("y = sin(x)", fontsize=16)

# changing font size of tick labels and adjusting tick parameters
ax.tick_params(labelsize=16, direction="in", length=10, width=1)

plt.tight_layout()
plt.show()
```

## Saving figure
```python
import numpy as np
import matplotlib.pyplot as plt

x = np.linspace(0, 4*np.pi, 100)
y = np.sin(x)

fig, ax = plt.subplots()

ax.plot(x, y)
plt.savefig("sin.png")
plt.close()
```
