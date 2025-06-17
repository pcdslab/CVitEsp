# CViTEsp
# System Requirements
System with Ubuntu 20.04 or later with at least 4 CPU cores, atleast 1 GPU, 64GBs of memory and greater than 30GB of available storage is recommended. Other Python 3.10.0 or higher and its built-in libraries. All needed packages ae detailed in the `requirments.txt` file and can be downloaded following the setup instructions below.

# Setup

1. **Check the pip Version**:
   - Verify if pip is installed by running the following command:
     ```sh
     pip --version
     ```
   - If pip **is installed**, you should see an output similar to:
     ```console
     ppara014@dragon:~/ESPFormer$ pip --version
     pip 24.0 from /usr/lib/python3.12/site-packages/pip (python 3.12)
     ```
   - If pip is installed, you can skip to step 3.

2. **Install pip** (if not installed):
   - If you receive an error or no output when checking the pip version, install pip by running:
     ```sh
     sudo apt-get install python-pip
     ```
   - (You may need sudo permissions if you're working on a shared resource.)

3. **Verify if venv is Installed**:
   - Ensure that the `venv` module is available by running:
     ```sh
     python3 -m venv --help
     ```
   - If `venv` **is available**, you should see an output similar to:
     ```console
     ppara014@dragon:~/ESPFormer$ python3 -m venv --help
     usage: venv [-h] [--system-site-packages] [--symlinks | --copies] [--clear] [--upgrade] [--without-pip] [--prompt PROMPT] [--upgrade-deps] ENV_DIR [ENV_DIR ...]

     Creates virtual Python environments in one or more target directories.

     positional arguments:
     ENV_DIR               A directory to create the environment in.

     options:
     -h, --help            show this help message and exit
     --system-site-packages
                           Give the virtual environment access to the system site-packages dir.
     --symlinks            Try to use symlinks rather than copies, when symlinks are not the default for the platform.
     --copies              Try to use copies rather than symlinks, even when symlinks are the default for the platform.
     --clear               Delete the contents of the environment directory if it already exists, before environment creation.
     --upgrade             Upgrade the environment directory to use this version of Python, assuming Python has been upgraded in-place.
     --without-pip         Skips installing or upgrading pip in the virtual environment (pip is bootstrapped by default)
     --prompt PROMPT       Provides an alternative prompt prefix for this environment.
     --upgrade-deps        Upgrade core dependencies (pip) to the latest version in PyPI

     Once an environment has been created, you may wish to activate it, e.g., by sourcing an activate script in its bin directory.
     ```
   - If `venv` is installed, skip to step 5.

4. **Install venv** (if not available):
   - If `venv` is not available or returns an error, install it by running:
     ```sh
     sudo apt install python3.12-venv
     ```
   - (Sudo permissions may be required.)

5. **Create a Virtual Environment**:
   - Create a virtual environment named `myenv` (you can choose a different name if preferred) by running:
     ```sh
     python3 -m venv myenv
     ```

6. **Activate the Virtual Environment**:
   - Activate the virtual environment by running:
     ```sh
     source myenv/bin/activate
     ```

7. **Upgrade pip**:
   - Update pip to the latest version by running:
     ```sh
     python -m pip install --upgrade pip
     ```

8. **Download the Repository**:
   - Clone the repository to your local machine and navigate to the project directory by running:
     ```sh
     git clone https://github.com/pcdslab/CVitEsp.git
     cd CVitEsp
     ```
   - For more information, see [managing repositories](https://docs.github.com/en/repositories/creating-and-managing-repositories/cloning-a-repository).

9. **Install Required Packages**:
   - Install the necessary Python packages by running:
     ```sh
     pip install torch==2.4.0 torchvision==0.19.0 torchaudio==2.4.0 --index-url https://download.pytorch.org/whl/cu118
     python3 -m pip install -r requirements.txt
     ```

You are now ready to retrain the models and generate results.

# Training Models

1. **Data Acquisition**:
   - To create dataset please see [MLSPred-Bench](https://github.com/pcdslab/MLSPred-Bench).
   - To get processed dataset, please send an email request to **[saeed.researchlab@gmail.com]**

2. **Data Preparation**:
   - Once you have received the data, place the  data in the `Data` directory.

3. **Training CVit 1D Model on All Benchmarks**:
   - To train CSeg1D models across all benchmarks, execute the following command:
     ```bash
     python3 CviTModelsTraining/1D/cnn1d_segformer.py
     ```
   - To train CSwin1D models across all benchmarks, execute the following command:
     ```bash
     python3 CviTModelsTraining/1D/cnn1d_swin.py

4. **Training CVit 2D Model on All Benchmarks**:
   - To train CSeg2D models across all benchmarks, execute the following command:
     ```bash
     python3 CviTModelsTraining/2D/cnn2d_segformer.py
     ```
   - To train CSwin2D models across all benchmarks, execute the following command:
     ```bash
     python3 CviTModelsTraining/2D/cnn2d_swin.py

5. **Training SegSearched Model on All Benchmarks**:
   - To train model on benchmark 1 to 6, execute the following command:
     ```bash
     python3 SearchSpaceTraining/Seg/BM1to6.py
     ```
   - To train model on benchmark 7 to 12, execute the following command:
     ```bash
     python3 SearchSpaceTraining/Seg/BM7to12.py
     ```

6. **Training SwinSearched Model on All Benchmarks**:
   - To train model on benchmark 1 to 6, execute the following command:
     ```bash
     python3 SearchSpaceTraining/Swin/BM1to6.py
     ```
   - To train model on benchmark 7 to 12, execute the following command:
     ```bash
     python3 SearchSpaceTraining/Swin/BM7to12.py
     ```
    

7. **Post-Training Outputs**:
   - After training completes, you will find:
     - Model checkpoints saved at: 
        - CSeg1D : `CviTModelsTraining/1D/ModelCheckpoint/Seg`
        - CSwin1D : `CviTModelsTraining/1D/ModelCheckpoint/Swin`
        - CSeg2D : `CviTModelsTraining/2D/ModelCheckpoint/Seg`
        - CSwin2D : `CviTModelsTraining/2D/ModelCheckpoint/Swin`
        - SegSearched : `SearchSpaceTraining/Seg/ModelCheckpoint`
        - SwinSearched : `SearchSpaceTraining/Swin/ModelCheckpoint`

     - CSV files containing predicted probabilities and true labels at:
     
       - CSeg1D : `CviTModelsTraining/1D/ResultsCSV/Seg`
        - CSwin1D : `CviTModelsTraining/1D/ResultsCSV/Swin`
        - CSeg2D : `CviTModelsTraining/2D/ResultsCSV/Seg`
        - CSwin2D : `CviTModelsTraining/2D/ResultsCSV/Swin`
        - SegSearched : `SearchSpaceTraining/Seg/ResultsCSV`
        - SwinSearched : `SearchSpaceTraining/Swin/ResultsCSV`

    

# Generating Interpretability Figures

1. **Data Acquisition**:
    - To get raw eeg montage data and meta data, please send an email request to **[saeed.researchlab@gmail.com]**

2. **Data Preparation**:
   - Once you have received the data, place the  data in the `InterpretabiltyFinal/Data` directory.

3. **Generating interpretablity**:
    - To generate the interpretablity images for CSeg1D, execute the following command:
     ```bash
     python3 InterpretabiltyFinal/FiringPowerEEGSuperImposedCVitSeg1D.py
     ```
4. **Post Script Outcome**:
    - Generated images will be saved in:
      `InterpretabiltyFinal/figures/CSeg1d` 