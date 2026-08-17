import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
class Loader:
    def __init__(self,path):
        self.path=path.strip().strip('"').strip("'")
    def read(self):
        extension=Path(self.path).suffix.lower()
        if extension in[".csv",".txt"]:
            return pd.read_csv(self.path)
        elif extension in [".xlsx",".xls"]:
            return pd.read_excel(self.path)
        elif extension==".json":
            return pd.read_json(self.path)
        elif extension in [".html",".htm"]:
            return pd.read_html(self.path)[0]
        else:
            raise ValueError(f" file unsupported extension :{extension}")
    
path=input("enter the path of the data file")
target=input("enter the output")
data=Loader(path)
df=data.read()
y=df.loc[:,[target]]
X=df.drop(coulmns=[target])
columns=X.columns
num_columns=[]
cat_columns=[]
for i in columns:
    if X.loc[:,i].dtype in ["int64","int32","float64","float32"]:
        num_columns.append(i)
    else:
        cat_columns.append(i)
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.preprocessing import OneHotEncoder
from sklearn.preprocessing import LabelEncoder
if y.dtype not in ["int64","int32","float64","float32"] and is_classification:
    encoder=LabelEncoder()
    y=encoder.fit_transform(y)
    
from sklearn.model_selection import GridSearchCV
from sklearn.model_selection import train_test_split
X_train,X_test,y_train,y_test=train_test_split(X,y,random_state=42,test_size=0.2)
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.discriminant_analysis import QuadraticDiscriminantAnalysis
class Preprocessing:
    def __init__(self,df,num_columns,cat_columns,y):
        self.df=df
        self.num_columns=num_columns
        self.cat_columns=cat_columns
        self.y=y
    def SimpleImputer_class(self):
        imputer1 = SimpleImputer(
                                missing_values=np.nan,   
                                strategy="mean",         
                                fill_value=None)
        return imputer1.fit_transform(self.df[self.num_columns])
    def SimpleImputer_regression(self):
        imputer2 = SimpleImputer(
                                missing_values=np.nan,   
                                strategy="most_frequent",         
                                fill_value=None)
        return imputer2.fit_transform(self.df[self.cat_columns])

    def LabelEncoder(self):
        encoder=LabelEncoder()
        return encoder.fit_transform(self.y)
    def OneHotEncoder(self):
        encoder=OneHotEncoder(sparse_output=False)
        return encoder.fit_transform(self.df[self.cat_columns])
    def StandarScaler(self):
        scaler=StandardScaler()
        return scaler.fit_transform(self.df[self.num_columns])
    def MinMaxScaler(self):
        scaler=MinMaxScaler()
        return scaler.fit_transform(self.df[self.num_columns])
    
    
    
class Classification:
    def __init__(self,model,parameter_grid,X_train,y_train,X_test):
        self.model=model
        self.parameter_grid=parameter_grid
        self.X_train=X_train
        self.y_train=y_train
        self.X_test=X_test
    def modelevaluator(self,parameter_grid):
        ### will going to use grid search cv for best parameters and hyperparameter tuning
        grid=GridSearchCV(self.model,
                          parameter_grid=self.parameter_grid,
                          cv=10,
                          scoring="accuracy",
                          n_jobs=-1)
        grid.fit(self.X_train,self.y_train)
        return grid.predict(self.X_test)

from sklearn.metrics import confusion_matrix
from sklearn.metrics import classification_report

class Performance_classification(Classification):
    def __init__(self,y_test,y_hat):
        self.y_test=y_test
        self.y_hat=y_hat
    def accuracy(self):
        return accuracy_score(self.y_test,self.y_hat)
    def f1_score(self):
        return f1_score(self.y_test,self.y_hat)
    def precision(self):
        return precision_score(self.y_test,self.y_hat,average="weighted")
    def recall(self):
        return recall_score(self.y_test,self.y_hat)
    def get_confusion_matrix(self):
        return confusion_matrix(self.y_test,self.y_hat)
    def get_classification_report(self):
        cr=classification_report(self.y_test,self.y_hat,output_dict=True)
        df=pd.DataFrame(cr).T
        return df
from sklearn.ensemble import VotingClassifier

class Ensemble(Classification):
    def __init__(self,models,parameter_grid,X_train,X_test,y_train):
        self.models=models
        estimators=[]
        for name,model in self.models.items():
            estimators.append((name, model))
        voting=VotingClassifier(estimators=estimators,voting="soft")
        super().__init__(
            voting,
            parameter_grid,
            X_train,
            y_train,
            X_test
        )
