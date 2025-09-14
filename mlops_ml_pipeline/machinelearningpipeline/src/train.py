import pandas as pd
from sklearn.ensemble import RandomForestClassifier
import pickle
import yaml
from sklearn.metrics import accuracy_score,confusion_matrix,classification_report
import mlflow
from mlflow.models import infer_signature
import os
from sklearn.model_selection import train_test_split,GridSearchCV
from urllib.parse import urlparse ## This will be used inorder to get the schema of our remote repository url

os.environ['MLFLOW_TRACKING_URI'] = "https://dagshub.com/amritanshubhardwaj12crosary/machinelearningpipeline.mlflow" ## This uri is available -> to to ur repo in dagshub their click on remote button("green colored on top right corner")-> there click experiments -> uri is available under the header MLflow Tracking remote.
os.environ['MLFLOW_TRACKING_USERNAME'] = "amritanshubhardwaj12crosary" ##Username availble in the same section as above in header MLflow tracking
os.environ['MLFLOW_TRACKING_PASSWORD'] = "0fb168e7cb38689121e16da0859f210fbc442180" ## repo on dagshub -> remote button -> data -> dvc -> go below u will see secret access key -> this is ur password

def hyperparameter_tuning(X_train,y_train,param_grid):
    rf = RandomForestClassifier()
    grid_search = GridSearchCV(estimator=rf,param_grid=param_grid,cv=3,n_jobs=-1,verbose=2) ## n_jobs=-1 means go ahead and use all the cores in my machine
    grid_search.fit(X_train,y_train)
    return grid_search

## Load the parameters from params.yaml
params = yaml.safe_load(open("params.yaml"))["train"] ## is baar params.yaml file se train key call huyi.
## basically from this code we are reading the params.yaml file , train is the key from where we are reading this

## train function with same parameters as in train key in params.yaml file
def train(data_path,model_path,random_state,n_estimators,max_depth):
    data = pd.read_csv(data_path)
    X = data.drop(columns=["Outcome"]) ## Dropping the output column remaining is the input data(independent features).
    y = data['Outcome'] ## Output feature

    mlflow.set_tracking_uri("https://dagshub.com/amritanshubhardwaj12crosary/machinelearningpipeline.mlflow") ## same as set above

    ## start the mlflow run
    with mlflow.start_run():
        ## split the dataset into training and test sets
        X_train,X_test,y_train,y_test = train_test_split(X,y,test_size=0.20)
        signature = infer_signature(X_train,y_train) ## for my input and output schema

        ## Define Hyperparameter grid
        param_grid = {
            'n_estimators':[100,200],
            'max_depth':[5,10,None],
            'min_samples_split':[2,5],
            'min_samples_leaf':[1,2]
        }
        ## Perform hyperparameter tuning
        grid_search = hyperparameter_tuning(X_train,y_train,param_grid)

        ## get the best model
        best_model = grid_search.best_estimator_

        ## predict and evaluate the model
        y_pred = best_model.predict(X_test)
        accuracy = accuracy_score(y_test,y_pred)
        print(f"Accuracy:{accuracy}")

        ## Log additional metrics
        mlflow.log_metric("accuracy",accuracy)
        mlflow.log_param("best_n_estimations",grid_search.best_params_['n_estimators'])
        mlflow.log_param("best_max_depth",grid_search.best_params_['max_depth'])
        mlflow.log_param("best_sample_split",grid_search.best_params_['min_samples_split'])
        mlflow.log_param("best_samples_leaf",grid_search.best_params_['min_samples_leaf'])

        ## Log the confusion matrix and classification report
        cm = confusion_matrix(y_test,y_pred)
        cr = classification_report(y_test,y_pred)

        mlflow.log_text(str(cm),"confusion_matrix.txt")
        mlflow.log_text(cr,"classification_report.txt")

        tracking_url_type_store = urlparse(mlflow.get_tracking_uri()).scheme

        if tracking_url_type_store != 'file':
            mlflow.sklearn.log_model(best_model,"model") ## when its not file type -> we also pass registered_model_name = "Best Model" -> but currently that parameter(registered_model_name) is not available in this MLFlow version. U can register model manually by going at mlflow ui from dagshub -> way is written below
        else:
            mlflow.sklearn.log_model(best_model,"model",signature=signature) ## use signature when its file type

        ## create the directory to save the model
        os.makedirs(os.path.dirname(model_path),exist_ok=True) ## model_path in yaml file is passed 

        filename = model_path
        pickle.dump(best_model,open(filename,'wb'))  ## dumping the best_model by opening the file path 'filename' and using write by model
        ## basically we are opening the file in write by mode and dump our best model. -> name of the model will be nothing but model.pkl  

        print(f"Model saved to {model_path}")

if __name__ == "__main__":
    train(params['data'],params['model'],params['random_state'],params['n_estimators'],params['max_depth'])   ## params is initalized above for reading the parameters from params.yaml file for the train key     

## u will be able to see experiments for the repository u have created on dagshub.
## running individually by using python src/train.py
## note: dagshub is only compatible with mlflow version <= 2.8.1
## in dagshub experiments u also have the option to go mlflow ui -> U will be able to see ur logged experiments in visualized form
## There that mlflow ui is running inside dagshub. -> for that particular repository
## In MLFlow ui when u go to artifacts u will also have code to how to evaluate or predict from the model.
## pipeline : preprocess -> train -> evaluate
## then with the help of dvc we will connect all the pipeline