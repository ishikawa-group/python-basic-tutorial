# Class in python

## Object-oriented programming in Python
* In non-object-oriented programming, a function that treats some data is independent of the data structure. For example, the multiplications of a scalar, a vector, and a matrix are all different procedures.
* Therefore, you have to write a function for each of them: `multiply_scaler`, `multiply_vector`, and `multiply_matrix`, for example.
* In object-oriented programming, the function that treats the data (object) is defined together with the data itself: *the object comes first, and its functions belong to it*.
* Object-oriented programming usually has some merits. For example, the code is easier to read, and more robust to errors (wrong coding).

## Class
* A class is a template for an object. In a class, you define the *data structure* and the functions.
* The data or variables belonging to a class are called *attributes*. The functions are usually called *methods*.
* Making an object from a class in the main routine is called *instantiation*, and the object is called an *instance*.

---

## Defining a class in Python
* A basic class is defined as follows.
  ```python
  class SimpleData:
      a = 0
      b = 0

      def sum(self):
          c = self.a + self.b
          return c
  
      def set(self, a, b):
          self.a = a
          self.b = b
  ```
* A method needs *at least one argument*, and `self` is used for this purpose. It means the instance itself, and *should always be included*.
* `sum` and `set` are the methods belonging to `SimpleData`.
* `a = 0` and `b = 0` at the top are *class variables*: they are shared by all the instances, and they are used as the initial values here.
* In `set`, the *instance variables* `self.a` and `self.b` are set. Each instance has its own values.

* You can use the above class in the main routine, as
  ```python
  data1 = SimpleData()
  data1.set(1, 2)
  print(data1.sum())
  ```
* You can access a variable belonging to the object with `.` (dot). Such a variable is called an *instance variable*.
  ```python
  a1 = data1.a
  b1 = data1.b
  ```

## special methods
* Special methods (also called **magic methods** or **dunder methods**) are methods with double underscores (`__`) at the beginning and end of their names.
* These methods allow your own classes to work with Python's built-in functions and operators.
* For example:
  - `__len__` allows `len(your_object)` to work
  - `__getitem__` allows `your_object[index]` to work
  - `__str__` allows `print(your_object)` to display meaningful output
* **Why do we need to define them ourselves?**
  - By default, Python doesn't know how to apply the built-in operations to your own class.
  - By defining special methods, you tell Python how your class should behave with standard operations.
  - This makes your objects more intuitive and "Pythonic" to use.

1. `__init__`
* This is called the *constructor*. It is the special method that is called when the class is instantiated. It is written like
  ```python
  def __init__(self):
      self.a = 0
      self.b = 0
  ```

2. `__call__`
* This is called when the instance is called like a function.
  ```python
  class Hello:
      def __init__(self):
          print("init is called")

      def __call__(self):
          print("call is called")

  hello = Hello()
  hello()
  ```

3. `__len__`
* This is called when `len()` is used on the instance.
  ```python
  class MyList:
      def __init__(self, items):
          self.items = items

      def __len__(self):
          return len(self.items)

  my_list = MyList([1, 2, 3, 4, 5])
  print(len(my_list))  # => 5
  ```

4. `__getitem__`
* This is called when you access an element with `[]` (indexing).
  ```python
  class MyList:
      def __init__(self, items):
          self.items = items

      def __len__(self):
          return len(self.items)

      def __getitem__(self, idx):
          return self.items[idx]

  my_list = MyList([10, 20, 30])
  print(my_list[0])  # => 10
  print(my_list[2])  # => 30
  ```
* `__len__` and `__getitem__` are commonly used in PyTorch Dataset classes.

---

## Exercise
* Create a Car class with the following specifications:

1. Attributes:
* maker: Maker of the car (string)
* model: Model of the car (string)
* year: Year the car was manufactured (integer)
* mileage: Total distance the car has run, in km (it starts from 0)

2. Methods:
* `__init__`: Constructor method to initialize the attributes. It receives the maker, model, and year, and sets the mileage to 0.
* drive: Method that receives a distance and adds it to the mileage.
* display_info: Method that prints out the maker, model, year, and mileage of the car.
* Create two instances of the Car class. Call `drive` a few times for one of them, and display the information of both.

[answer](./answer.md#class)

---

## superclass
* A **superclass** (also called parent class or base class) is a class that other classes can inherit from.
* **Why do we need superclass?**
  - To avoid code duplication: common attributes and methods can be defined once in the superclass
  - To organize code hierarchically: related classes share a common parent
  - To make code more maintainable: changes to shared behavior only need to be made in one place

* **Inheritance** is the mechanism that allows a class (child/subclass) to inherit attributes and methods from another class (parent/superclass).
  - The child class automatically has all the features of the parent class
  - The child class can add new features or override existing ones

* As an example, let's make classes for a soccer player and a baseball player.
  ```python
  class SoccerPlayer:
      def __init__(self, name, age):
          self.name = name
          self.age = age

      def self_introduce(self):
          print(f"I'm {self.name}, {self.age} years old.")

      def kick(self):
          print("Kick!")

  class BaseballPlayer:
      def __init__(self, name, age):
          self.name = name
          self.age = age

      def self_introduce(self):
          print(f"I'm {self.name}, {self.age} years old.")

      def catch(self):
          print("Catch!")
  ```
* The `self_introduce` method is common to the two classes, so we do not want to write it twice.
* To do this, let's define a `Person` class, and let `SoccerPlayer` and `BaseballPlayer` inherit from it. This is the **inheritance** explained above.
  ```python
  class Person:
      def __init__(self, name, age):
          self.name = name
          self.age = age

      def self_introduce(self):
          print(f"I'm {self.name}, {self.age} years old.")

  # put Person as the argument of the class definition
  class SoccerPlayer(Person):
      def kick(self):
          print("Kick!")

  class BaseballPlayer(Person):
      def catch(self):
          print("Catch!")

  s1 = SoccerPlayer("Messi", 36)
  b1 = BaseballPlayer("Okada", 66)

  # Now SoccerPlayer and BaseballPlayer classes can use 
  # self_introduce, because they inherit the Person class.
  s1.self_introduce()
  b1.self_introduce()
  ```
* A child class can also have its own attributes. To add them, call `super().__init__()` in `__init__` of the child class.
  ```python
  # Person class is the same as above

  class SoccerPlayer(Person):
      def __init__(self, name, age, is_striker):
          # call __init__ of the base class
          super().__init__(name, age)
          # is_striker attribute is only for SoccerPlayer
          self.is_striker = is_striker

      def self_introduce(self):
          super().self_introduce()
          print("I'm a soccer player.")

          if self.is_striker:
              print("I'm a striker.")

      def kick(self):
          print("Kick!")

  s1 = SoccerPlayer("Messi", 36, True)

  s1.self_introduce()
  ```
