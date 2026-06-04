## Conduit Perfusion Example Case

Welcome to the example case of svvascularize (this repo uses an older version of svv that was frozen in April 2025). Note that these instructions apply to MacOS/Linux systems (WSL is recommended for Windows machines due to the dependency on svZeroDsolver). 

### Installation Instructions 
Create a virtual environment with python version 3.9.6. 

1. Navigate to the cloned project repo. 
2. Install Python 3.9.6 using pyenv. Depending on your machine setup, this may not work. The important thing is to install version 3.9.6 for this pipeline to work.  
```
brew install pyenv
pyenv install 3.9.6
pyenv local 3.9.6
```
Verify the python version: `python --version`     

3. Create the virtual environment: `python -m venv .venv`
4. Activate this environment: `source .venv/bin/activate`
5. Install all the required dependencies by calling `pip install -r requirements.txt` 

### Workflow Instructions 

1. Run `SimulationCreations.ipynb`. This script generates the mesh files of the vascular tree so that it can be solved by svZeroDsolver.
2. Once the `SimulationCreations.ipynb` is run, then a new folder with the mesh files should be generated. Navigate to this directory: `./networks_B100_ININ` and open the `run.py` file. 
3. The `run.py` file contains some python code that needs to be replaced. This code can be found at the bottom of the `SimulationCreations.ipynb` notebook. Once the code has been replaced, execute `run.py`. 
4. Then run `python post_process.py` to post-process the 0D simuation results. 
5. Then run `python python plot_0d_results_to_3d.py` to plot the results back to a 3D vascular tree mesh. Several timeseries directories should now be populated (these include image files and .vtp files that can be opened in Paraview). 
6. Finally, back to the main directory of the repo and run `python compute_concentration_profile.py`. This script now outputs the tissue concentrations onto the full volume mesh. Note that this tissue concentration is a crude approximation to the Darcy problem. 

The full computational pipeline is illustrated below.  
![Workflow](Workflow.png)


