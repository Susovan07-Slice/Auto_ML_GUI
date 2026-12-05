
### Libraries
import ast
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.preprocessing import OneHotEncoder
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import GridSearchCV
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.discriminant_analysis import QuadraticDiscriminantAnalysis
from sklearn.decomposition import PCA
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import confusion_matrix
from sklearn.metrics import classification_report
from sklearn.ensemble import VotingClassifier
from sklearn.metrics import accuracy_score
from sklearn.metrics import f1_score
from sklearn.metrics import precision_score
from sklearn.metrics import recall_score
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import MinMaxScaler
from xgboost import XGBClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.ensemble import AdaBoostClassifier
from lightgbm import LGBMClassifier
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.linear_model import RidgeClassifier
from sklearn.neural_network import MLPClassifier



### File Loader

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
X=df.drop(columns=[target])


columns=X.columns
num_columns=[]
cat_columns=[]
for i in columns:
    if X.loc[:,i].dtype in ["int64","int32","float64","float32"]:
        num_columns.append(i)
    else:
        cat_columns.append(i)


### Data Preprocessing
s=input("is this a classification problem? (yes/no): ")
is_classification=s.lower()=="yes"
if y.dtype not in ["int64","int32","float64","float32"] and is_classification:
    encoder=LabelEncoder()
    y=encoder.fit_transform(y)

X_train,X_test,y_train,y_test=train_test_split(X,y,random_state=42,test_size=0.2)

### data preprocessing

class Preprocessing:
    def __init__(self,df,num_columns,cat_columns,y):
        self.df=df
        self.num_columns=num_columns
        self.cat_columns=cat_columns
        self.y=y
    def SimpleImputer_class(self):
        imputer1 = SimpleImputer(
                                missing_values=np.nan,   
                                strategy="median",         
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
    def OneHotEncoder(self,x):
        encoder=OneHotEncoder(sparse_output=False)
        return encoder.fit_transform(x)
    def StandardScaler(self,x):
        scaler=StandardScaler()
        return scaler.fit_transform(x)
    def MinMaxScaler(self,x):
        scaler=MinMaxScaler()
        return scaler.fit_transform(x)


preprocessor=Preprocessing(df,num_columns,cat_columns,y)


a=preprocessor.SimpleImputer_class()
b=preprocessor.SimpleImputer_regression()
y=preprocessor.LabelEncoder()
b=preprocessor.OneHotEncoder(b)
a=preprocessor.StandardScaler(a)
X_final=pd.concat([pd.DataFrame(a),pd.DataFrame(b)],axis=1)
s=input("is this a classification problem? (yes/no): ")
is_classification=s.lower()=="yes"
if y.dtype not in ["int64","int32","float64","float32"] and is_classification:
    encoder=LabelEncoder()
    y=encoder.fit_transform(y)

X_train,X_test,y_train,y_test=train_test_split(X_final,y,random_state=42,test_size=0.2)


class Classification:
    def __init__(self,model,parameter_grid,X_train,y_train,X_test):
        self.model=model
        self.parameter_grid=parameter_grid
        self.X_train=X_train
        self.y_train=y_train
        self.X_test=X_test
    def modelevaluator(self,parameter_grid):
        ### will going to use grid search cv for best parameters and hyperparameter tuning
        if isinstance(self.model,(SVC,LogisticRegression,DecisionTreeClassifier,XGBClassifier,RandomForestClassifier,AdaBoostClassifier,KNeighborsClassifier,
                                  LGBMClassifier,GradientBoostingClassifier,ExtraTreesClassifier,RidgeClassifier,LinearDiscriminantAnalysis,
                                  QuadraticDiscriminantAnalysis,GaussianNB,VotingClassifier,MLPClassifier)) and self.parameter_grid:
            
            grid=GridSearchCV(estimator=self.model,
                              param_grid=self.parameter_grid,
                              cv=10,
                              scoring="accuracy",
                              n_jobs=-1)
            grid.fit(X=self.X_train,y=self.y_train)
            y_hat = grid.predict(X=self.X_test)
            y_prob = grid.predict_proba(X=self.X_test) if hasattr(grid, "predict_proba") else None
            return y_hat, y_prob
        else:
            self.model.fit(self.X_train, self.y_train)
            y_hat = self.model.predict(self.X_test)
            y_prob = self.model.predict_proba(self.X_test) if hasattr(self.model, "predict_proba") else None
            return y_hat, y_prob


## performance metrics for classification


class Performance_classification():
    def __init__(self,y_test,y_hat,y_prob=None):
        self.y_test=y_test
        self.y_hat=y_hat
        self.y_prob=y_prob
    def accuracy(self):
        return accuracy_score(self.y_test,self.y_hat)
    def f1_score(self):
        return f1_score(self.y_test,self.y_hat)
    def precision(self):
        return precision_score(self.y_test,self.y_hat,average="weighted")
    def recall(self):
        return recall_score(self.y_test,self.y_hat)
    def roc_auc(self):
        if self.y_prob is not None:
            # Handle multi-class vs binary automatically
            if len(np.unique(self.y_test)) > 2:
                return roc_auc_score(self.y_test, self.y_prob, multi_class="ovr")
            else:
                # For binary classification, roc_auc_score expects probabilities of the positive class
                # So we take the second column of y_prob if it's 2D
                if len(self.y_prob.shape) == 2:
                    return roc_auc_score(self.y_test, self.y_prob[:, 1])
                return roc_auc_score(self.y_test, self.y_prob)
        else:
            return "y_prob is required for ROC-AUC"
    def get_confusion_matrix(self):
        return confusion_matrix(self.y_test,self.y_hat)
    def get_classification_report(self):
        cr=classification_report(self.y_test,self.y_hat,output_dict=True)
        df=pd.DataFrame(cr).T
        return df



DEFAULT_PARAMETERS_GRIDS= {
    # 1. Linear Models
    "LogisticRegression": {
        "penalty": ["l2"],
        "C": [0.01, 0.1, 1.0, 10.0],
        "solver": ["lbfgs", "liblinear"],
        "max_iter": [500] # Increased to prevent convergence warnings
    },
    "RidgeClassifier": {
        "alpha": [0.1, 1.0, 10.0, 100.0],
        "solver": ["auto", "svd", "cholesky"]
    },
    
    # 2. Support Vector Machine
    "SVC": {
        "C": [0.1, 1.0, 10.0],
        "kernel": ["linear", "rbf"],
        "gamma": ["scale", "auto"],
        "probability": [True] # Needed to get y_prob for ROC-AUC
    },
    
    # 3. Tree-based Models
    "DecisionTreeClassifier": {
        "criterion": ["gini", "entropy"],
        "max_depth": [None, 10, 20, 30],
        "min_samples_split": [2, 5, 10]
    },
    "RandomForestClassifier": {
        "n_estimators": [50, 100, 200],
        "max_depth": [None, 10, 20],
        "min_samples_split": [2, 5, 10]
    },
    "ExtraTreesClassifier": {
        "n_estimators": [50, 100, 200],
        "max_depth": [None, 10, 20],
        "min_samples_split": [2, 5, 10]
    },
    
    # 4. Boosting Models (High Performance)
    "GradientBoostingClassifier": {
        "n_estimators": [50, 100, 200],
        "learning_rate": [0.01, 0.1, 0.2],
        "max_depth": [3, 5, 7]
    },
    "AdaBoostClassifier": {
        "n_estimators": [50, 100, 200],
        "learning_rate": [0.01, 0.1, 1.0]
    },
    "XGBClassifier": {
        "n_estimators": [50, 100, 200],
        "learning_rate": [0.01, 0.1, 0.2],
        "max_depth": [3, 5, 7],
        "eval_metric": ["logloss"] # Prevents XGBoost warnings
    },
    "LGBMClassifier": {
        "n_estimators": [50, 100, 200],
        "learning_rate": [0.01, 0.1, 0.2],
        "num_leaves": [31, 50, 100],
        "verbose": [-1] # Mutes LightGBM warnings
    },
    
    # 5. Distance & Probability Based
    "KNeighborsClassifier": {
        "n_neighbors": [3, 5, 7, 9],
        "weights": ["uniform", "distance"],
        "p": [1, 2] # 1 is Manhattan, 2 is Euclidean
    },
    "GaussianNB": {
        "var_smoothing": [1e-9, 1e-8, 1e-7]
    },
    
    # 6. Discriminant Analysis
    "LinearDiscriminantAnalysis": {
        "solver": ["svd", "lsqr"]
    },
    "QuadraticDiscriminantAnalysis": {
        "reg_param": [0.0, 0.1, 0.5, 0.9]
    },
    
    # 7. Neural Networks
    "MLPClassifier": {
        "hidden_layer_sizes": [(50,), (100,), (50, 50)],
        "activation": ["tanh", "relu"],
        "alpha": [0.0001, 0.05],
        "learning_rate": ["constant", "adaptive"],
        "max_iter": [500] # Prevent convergence warnings
    }
}


USER_INPUT_DICT = {}
use_defaults = input("\nDo you want to use the default parameter grids for all models? (yes/no): ").strip().lower()
if use_defaults == 'yes':
    USER_INPUT_DICT = DEFAULT_PARAMETERS_GRIDS.copy()
else:
    print("\nFor each model, enter a custom dictionary.")
    print("If you want to use the default parameters for a model, just press ENTER.")
    for i, default_grid in DEFAULT_PARAMETERS_GRIDS.items():
            print(f"\n--- Model: {i} ---")
            print(f"Default: {default_grid}")
            user_input = input("Enter custom parameters (or press Enter for default): ").strip()
            
            if user_input == "":
                # User pressed Enter, use the default grid
                USER_INPUT_DICT[i] = default_grid
            else:
                try:
                    # ast.literal_eval safely converts the string to a dictionary
                    USER_INPUT_DICT[i] = ast.literal_eval(user_input)
                except Exception as e:
                    print(f"⚠️ Invalid dictionary format! Falling back to default parameters for {i}.")
                    USER_INPUT_DICT[i] = default_grid