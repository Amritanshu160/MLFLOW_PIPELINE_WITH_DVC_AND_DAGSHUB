import pandas as pd
import sys
import yaml ## to read params.yaml file
import os

## Load parameters from param.yaml
params = yaml.safe_load(open("params.yaml"))['preprocess'] ## preprocess is the key we are calling from 'params.yaml' file.

def preprocess(input_path,output_path):
    data = pd.read_csv(input_path)

    os.makedirs(os.path.dirname(output_path),exist_ok=True)  ## making a directory with the output path , if the folder exists set it to true
    data.to_csv(output_path,header=None,index=False) ## saving the data in form of csv in the output path
    print(f"Preprocessed data saved to {output_path}")

if __name__ == "__main__":
    preprocess(params["input"],params["output"]) ## preprocess key ke andar two parameters hai: "input" and "output" in params.yaml file
     ## in terminal python src/preprocess.py -> to execute this file individually and not as a pipeline. Later we will connect all the files as pipeline
        