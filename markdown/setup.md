# Setting up the Python environment
* In this tutorial, we mainly use **Google Colaboratory (Google Colab)**.
* With Google Colab, you can use Python in the web browser, so you don't need to install anything on your computer.
* If you want to use Python on your own computer, see [Local environment (optional)](#local) at the bottom of this page.

## Google Colaboratory
* Google Colab is a free, cloud-based platform where you can write and run Python code using Jupyter notebooks.
* Python and major libraries (NumPy, Matplotlib, PyTorch, etc.) are already installed.
* You can use expensive GPUs (graphics processing units) in Google Colab for free, with some limitations.
* You only need a Google Account and a web browser.

### Setup
1. Sign in with your Google Account (make one if you don't have it).
2. Go to the Google Colaboratory page in your web browser.
    * https://colab.research.google.com/
3. Create a new notebook.
    * Choose "File(ファイル)" --> "New Notebook(ノートブックを新規作成)" to start a new Python notebook.
4. Use the notebook.
    * "+Code(コード)" inserts a code cell in your notebook.
    * In a code cell, you can write Python code. For example,
      ```python
      print("Hello, world!")
      ```
    * When you click the ">" button (or press Shift + Enter), the code is executed, and the result is shown below the cell.
    * Variables are kept between the cells, so you can use a variable defined in a previous cell.
5. Save and share the notebook.
    * By default, the notebook is saved to your Google Drive: "My Drive(マイドライブ)" --> "Colab Notebooks".
    * "File" --> "Save" saves your notebook immediately.
    * "File" --> "Download(ダウンロード)" downloads the notebook (.ipynb) to your computer.

### Files
* Click the folder button in the left panel. Then the files in Google Colab are shown.
* You can upload files from your computer by drag and drop to this panel.
* You can also edit a Python script (.py) file directly in Google Colab: click the .py file in the directory tree.
* **The files in Google Colab are deleted when the runtime is disconnected.** Download the files you need to your computer, or save them to Google Drive.
* To use the files in your Google Drive, run the following in a code cell. Then your Google Drive appears at `/content/drive/MyDrive`.
  ```python
  from google.colab import drive
  drive.mount("/content/drive")
  ```

### Notebook-specific grammar
* A line starting with `!` is a *shell command*.
    * For example, `!ls` shows the files, and `!pip install numpy` installs a library.
* A line starting with `%` is a *magic command*.
    * For example, use `%cd` to change the directory (not `!cd`, because `!` starts a new shell).
    * To execute a Python script (.py) file, use `%run`, like `%run test.py`.

### Using GPU
1. Open the "Runtime(ランタイム)" tab.
2. Choose "Change runtime type(ランタイムのタイプを変更)".
3. Choose the GPU you want, and save.

* You can check whether the GPU is available as follows (PyTorch is explained later).
  ```python
  import torch
  print(torch.cuda.is_available())  # => True when GPU is available
  ```
* Changing the runtime type restarts the runtime, so variables and files are lost. Choose the GPU before starting the calculation.

### Limitations
* The runtime is disconnected when you don't use it for a while, or when you use it for a long time (about 12 hours at most in the free version).
* In the free version, the time you can use the GPU is also limited.

(local)=

## Local environment (optional)
* This part is for those who want to use Python on their own computer. **You can skip it if you use Google Colab.**
* To set up the Python environment, you need the following two steps:
  1. Install pyenv
  2. Install Python
* Step 1 is different for Windows and Mac users, while step 2 is common.

### Installing pyenv
#### Windows
1. Install WSL2 (Windows Subsystem for Linux ver.2). The following is an example in Windows 10.
    1. Open "Windows Power Shell" or "Terminal" as Administrator.
    2. Type `wsl --set-default-version 2` (to be safe).
    3. Type `wsl --install -d Ubuntu`.
    4. After the installation is done, open `Ubuntu` from the applications.

* If the above doesn't work, open "Windows の機能の有効化、または無効化" and check that "Linux 用 Windows サブシステム" and "仮想マシンプラットフォーム" are ON.
* Note that WSL makes a home directory (`/home/your_name`), which is different from the Windows user directory (`C:\Users\your_name`).
* You can access the Windows files from Ubuntu. For example, `cd /mnt/c/Users/your_name/Desktop/` moves to the Desktop.
* It is useful to make a symbolic link from Ubuntu to Windows. To do so, run the following in the *Ubuntu terminal (not PowerShell)*.
  ```bash
  cd
  ln -s /mnt/c/Users/your_user_name/Desktop/ desktop
  ```

* If some commands are unavailable (e.g. vi), install them with a command like `sudo apt install vim`.

2. Install the dependencies.
    ```bash
    sudo apt update
    sudo apt -y upgrade
    ```
Then run the following.
  ```bash
  sudo apt -y install build-essential libssl-dev zlib1g-dev \
  libbz2-dev libreadline-dev libsqlite3-dev curl \
  libncursesw5-dev xz-utils tk-dev libxml2-dev libxmlsec1-dev libffi-dev liblzma-dev
  ```

3. Install pyenv.
    ```bash
    curl https://pyenv.run | bash
    ```

#### Mac
1. Install Homebrew (if it is not installed).
    + Copy the command in https://brew.sh/ja/ and run it in the terminal.
2. Install pyenv via Homebrew.
    ```bash
    brew install pyenv
    ```

#### Linux
`git clone https://github.com/pyenv/pyenv.git ~/.pyenv`

#### pyenv configuration (all environments)
1. Update the Bash configuration by executing the following three lines.
    ```bash
    echo 'export PYENV_ROOT="$HOME/.pyenv"' >> ~/.bashrc
    echo 'export PATH="$PYENV_ROOT/bin:$PATH"' >> ~/.bashrc
    echo 'eval "$(pyenv init -)"' >> ~/.bashrc
    ```
* If you are using zsh, replace `~/.bashrc` with `~/.zshrc`.

2. Reload the Bash configuration.
    ```bash
    source ~/.bashrc
    ```
* Again, if you are using zsh, replace `~/.bashrc` with `~/.zshrc`.

### Install Python using pyenv
1. List the available Python versions.
    ```bash
    pyenv install --list
    ```

2. Choose a version and install it (e.g., Python 3.12).
    ```bash
    pyenv install 3.12
    ```
* This will take some time.

3. Set the global Python version.
    ```bash
    pyenv global 3.12
    ```

4. Verify the installation.
    ```bash
    python --version
    ```

### Installing pip
* `pip` is the Python package manager.
* pip is installed together with Python, so you can use it after installing Python with pyenv.
* If it is not installed, run the following commands to install it (both Windows WSL2 and MacOS).
  1. `curl https://bootstrap.pypa.io/get-pip.py -o get-pip.py`
  2. `python get-pip.py`
* After installing pip, you can install a library like this: `pip install numpy`.

#### Python install from source
* When you don't have permission or the OS is old, installing Python via pyenv doesn't work.
* In that case, you need to install Python from the source code.
1. Make a directory and go there: `mkdir python`, `cd python`.
2. Get the tar.xz file from the web, using `wget`.
3. Extract it: `tar xvf Python-x.x.x.tar.xz`.
4. Run `./configure --prefix=/your_home/python`.
5. Run `make`, then `make install`.
* `pip` is also installed. Do not forget to set PATH, and to set aliases that map `python` -> `python3` and `pip` -> `pip3`.

##### Troubleshooting
* If you see `'ImportError: No module named '_tkinter', please install the python3-tk package'` (Windows),
  + run `sudo apt install python3-tk`.

### VScode
* Visual Studio Code (VS Code) is a free code editor made by Microsoft.
* It works on both Windows and Mac.

#### Setup
1. Download the installer from https://code.visualstudio.com/.
2. Install the extensions(拡張機能):
    + "Japanese Language Pack" (if you want).
    + "Python"

#### Writing Python script
1. Open the folder where the Python script is.
2. After writing the code, save the file.
3. Click the "run" command (">" button) to run the script.

* You can change the Python interpreter (for example, to the one of pyenv) by clicking "Python ..." in the bottom bar.
