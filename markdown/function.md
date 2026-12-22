# Function
* In this lecture, we learn how to define and use functions in Python.
* A **function** puts several instructions (or commands) together into one.
* First you **define** a function, and then you **call** it to use it.
* As an example, let's calculate the average scores of Math, English, and Science for students A and B.
  ```python
  stu_A_score = {"Math": 89, "English": 30, "Science": 86}
  stu_B_score = {"Math": 59, "English": 70, "Science": 65}

  aveA = (stu_A_score["Math"] + stu_A_score["English"] + stu_A_score["Science"])/3
  aveB = (stu_B_score["Math"] + stu_B_score["English"] + stu_B_score["Science"])/3

  print(f"Average of A is {aveA:.2f}, B is {aveB:.2f}")
  ```

* Taking the average is a common procedure, so you do not want to write it twice. With a function, you write it only once.
  ```python
  def average(scores):
      total = 0
      for key, val in scores.items():
          total += val
      ave = total/len(scores)
      return ave

  stu_A_score = {"Math": 89, "English": 30, "Science": 86}
  stu_B_score = {"Math": 59, "English": 70, "Science": 65}

  aveA = average(stu_A_score)
  aveB = average(stu_B_score)

  print(f"Average of A is {aveA:.2f}, B is {aveB:.2f}")
  ```

## Basic
* You can define a function with `def`, like
  ```python
  def say_hello():
      return "hello"
  ```

* A function `return`s the result when it is called. The returned value can be stored in a variable.
  ```python
  def say_hello():
      return "hello"

  s = say_hello()
  print(s)
  ```

* The `return` statement is not mandatory, so you can omit it like
  ```python
  def say_hello2():
      print("hello")

  say_hello2()
  ```

* However, I recommend writing `return` to be safe. If there is nothing to return, you can return `None`.
  ```python
  def say_hello3():
      print("hello")
      return None

  say_hello3()
  ```

## Exercise
* Define and call the function that receives a list of strings and returns one string in which all the elements are connected (`["ab", "cd", "ef"]` -> `"abcdef"`).

[answer](./answer.md#function-1)

## Argument
* An **argument** is a variable that you pass to the function. The function usually does some procedure using the argument. You can pass an argument like
  ```python
  def say_something(s):
      print(s)
      return None

  say_something("hello")
  ```

* You can set a default value for an argument, like
  ```python
  def say_something(s="hello"):
      print(s)
      return s

  say_something("good morning")
  say_something()
  ```

* You can also use multiple arguments.
  ```python
  def combine_string(s1, s2):
      new_string = s1 + " " + s2
      return new_string

  s = combine_string("Good", "Morning")
  print(s)
  ```

* You can also return multiple values, as
  ```python
  def say_strong(s1, s2):
      s1new = s1 + "!"
      s2new = s2 + "!"
      return s1new, s2new

  s1new, s2new = say_strong("Good", "Morning")
  print(s1new, s2new)
  ```

## Scope of variables
* When you define a function, you have to know about the *scope* of variables.
* A variable defined *inside* the function cannot be used outside the function.
  ```python
  def hello():
      i = 10
      print(i)
      return

  hello()   # => 10
  print(i)  # => not defined
  ```

* This is because `i` in the above function is a *local variable*.
* On the other hand, a variable defined outside the function is a *global variable*, so it can be accessed even inside the function.
  ```python
  i = 10
  def hello():
      print(i)
      return

  hello()
  ```

---

## Exercise
1. Create a function that takes two numbers as arguments and returns both their sum and their product. Call it and print the two results.
2. Create a function that receives a list (e.g. `[10, 20, 30]`) and a number `factor`, and then returns the new list in which each element is multiplied by `factor`. Set the default value of `factor` to 2, and call the function with and without `factor`.

[answer](./answer.md#function-2)
