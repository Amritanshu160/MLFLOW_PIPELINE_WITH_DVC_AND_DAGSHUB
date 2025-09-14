import pandas as pd
import pickle
from sklearn.metrics import accuracy_score
import yaml
import os
import mlflow
from urllib.parse import urlparse ## This will be used inorder to get the schema of our remote repository url

os.environ['MLFLOW_TRACKING_URI'] = "https://dagshub.com/amritanshubhardwaj12crosary/machinelearningpipeline.mlflow" ## This uri is available -> to to ur repo in dagshub their click on remote button("green colored on top right corner")-> there click experiments -> uri is available under the header MLflow Tracking remote.
os.environ['MLFLOW_TRACKING_USERNAME'] = "amritanshubhardwaj12crosary" ##Username availble in the same section as above in header MLflow tracking
os.environ['MLFLOW_TRACKING_PASSWORD'] = "0fb168e7cb38689121e16da0859f210fbc442180" ## repo on dagshub -> remote button -> data -> dvc -> go below u will see secret access key -> this is ur password

## Load parameters from params.yaml
params = yaml.safe_load(open("params.yaml"))["train"]

def evaluate(data_path,model_path):
    data = pd.read_csv(data_path)
    X = data.drop(columns=["Outcome"])
    y = data["Outcome"]

    mlflow.set_tracking_uri("https://dagshub.com/amritanshubhardwaj12crosary/machinelearningpipeline.mlflow")

    ## load the model from the disk
    model = pickle.load(open(model_path,'rb')) ## opening the path read it in read byte mode.

    predictions = model.predict(X) ## predicting on my input data
    accuracy = accuracy_score(y,predictions)
    ## log metrics to MLFLOW

    mlflow.log_metric("accuracy",accuracy)
    print("Model accuracy:{accuracy}")

if __name__ == "__main__":
    evaluate(params["data"],params["model"]) 

## Now we will try to connect all the three individual components(preprocess,train,evaluate) in the form of pipeline by using DVC .
# Step 1: dvc init
# Try to track the main raw data: 
# Step 2: dvc add data/raw/data.csv
# Step 3: Two more files have been created it raw folder -> 1. .gitignore 2. data.csv.dvc
# Use git add data/raw/.gitignore and git add data/raw/data.csv.dvc then -> git commit -m "Add raw data" 
## Note all this is to be done inside machinelearningpipeline -> use cd to get inside

## Connecting pipelines : Use dvc stage(a functionality) -> dvc will be able to define how ur corresponding step of ml workflow , how they
# really need to be executed and entire thing can be tracked in dvc.yaml file.
# dvc stage add -n preprocess
# The dvc stage add command is used to define stages in machine learning or data pipeline. These stages represent steps like data preprocessing,
# model training , or evaluation.
# 3 main important steps : preprocessing -> training -> evaluation( 3 important independent components) -> my entire ml pipeline should run this way.
# While running this ml pipeline internally we may perform : 1. MLFLOW Experiment 2. DVC Data Versioning 
# In order to define this in form of pipeline dvc has one functionality called as dvc stage and we can probably add any number of stage.
# dvc stage1-->stage which will be responsible for preprocessing later add second stage training , then add stage 3 which will be executing this evaluation phase.
# dvc stage1-->stage2-->stage3
# 
# Commands:
# dvc stage add -n preprocess\ -> preprocess is the name of the stage we have created(creating a new stage), -n name of the process created
#  -p preprocess.input , preprocess.output\ -> -p tracks the parameters which are written over here preprocess.input and preprocess.output
# preprocess input and output are already there in the yaml file.
# -d src/preprocess.py -d data/raw/data.csv\  -> -d determines the dependency on stage -> basically which files u require(we require preprocess.py and data.csv)
# -o data/preprocessed/data.csv\  -> -o determines the output of this stage which is the file path as given in the command.
## Then finally python src/preprocess.py
## Basically  dvc stage add -n preprocess   -p preprocess.input , preprocess.output  -d src/preprocess.py -d data/raw/data.csv  -o data/preprocessed/data.csv
## Above is the final command : after this dvc.yaml file will be created where stages will be defined where first stage is 'preprocess'
## 2nd stage is creating a training pipeline: dvc stage add -n train  -p train.data,train.model,train.random_state,train.n_estimators,train.max_depth  -d src/train.py  -d data/raw/data.csv  -o models/model.pkl  python src/train.py
## -p me params jo hai train ke woh same hai as in yaml file.

##After this 2nd stage is also added in dvc.yaml file.
## Best part of dvc.yaml file is that it will be executed in the same step stage by stage.

## 3rd stage is evaluation : dvc stage add -n evaluate  -d src/evaluate.py -d models/model.pkl -d data/raw/data.csv  python src/evaluate.py
## To run the entire pipeline we will do : dvc repro -> it will be running entire pipeline or entire stages all together.

## Commits:
## Go to remote -> go to Data -> DVC , there u have to set ur dagshub dvc remote -> code is already available there just copy , its under the section Add DagsHub DVC remote(add both the lines).
## Then setup credentials -> again code is available there
# After this finally : dvc pull -r origin then dvc push -r origin -> DVC files will be pushed to S3 bucket (3 files of DVC)
## then commit all those things : git add .  and then git commit -m "final changes" 
## then git push origin main -> push origin to main
## After this all the files will be pushed to the dagshub remote repo and u will also be able to see ur data pipeline is visualized form on the particular dagshub repo.
## in that repo folders same as here u can go to data.csv.dvc file then click history to see the track record.