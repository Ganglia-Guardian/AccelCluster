This is the python rewrite of the AccelCluster pipeline for Dr.Gu research. Briefly:
* WSL is used as the development environment
* uv is used as a dependency manager
* PyTest is used as the unit testing framework
* Sphinx is the documentation engine

Eventually the operation of the entire code base will be on the Sphinx, until then a short snippit about setting stuff up will be here.

```Data/``` is where the CSV of the HARP IMU data from the real recording session lives, as well as the associated recording. Both the ```.csv``` and ```.avi``` are tracked using git lfs.

Each file in ```src/``` is a self describing stage of the pipeline which contains it's own ```__main__``` routine such that they can be executed independently of one another.

## Set up on windows

I recommend following these [instructions](https://code.visualstudio.com/docs/remote/wsl) to set up the VS Code WSL environment. From the WSL connected VS code instance, open a new terminal (either from the command pallete with ```ctrl+shift+p``` or directly with ``` ctrl+shift+` ```) and execute the following commands:

```
curl -LsSf https://astral.sh/uv/install.sh | sh
uv python install
```
Before cloning, ensure that ```git-lfs``` is installed:

```
sudo apt install git-lfs
```

Clone this repository and navigate to that directory, be sure to ```checkout``` to this branch:

```
git clone git@github.com:Ganglia-Guardian/AccelCluster.git
cd AccelCluster
git checkout py_rewrite
```
The run  ```uv sync``` to get all the dependencies on the project. Each file can be ran independently with 

```
uv run file.py
```