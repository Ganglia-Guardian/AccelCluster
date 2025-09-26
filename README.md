This is the python rewrite of the AccelCluster pipeline for Dr.Gu research. Briefly:
* WSL is used as the development environment
* Poetry and pipx are used as dependency and environment managers, respectively
* PyTest is used as the unit testing framework
* Sphinx is the documentation engine

Eventually the operation of the entire code base will be on the Sphinx, until then short snippit on setting stuf up will be here.

```Data/``` is where the translated CSV of the HARP data from the real recording session lives. In the code it will likely be partitioned so that operations take a little less time and debugging becomes easier. The CSV is tracked with LFS

Looking ahead to making this program run on a premissions restricted HPC system, having a strictly locked versioning system would be the best.

Ideally, everything will be specifically and strictly typed.