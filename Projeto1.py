import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import LinearRegression
from sklearn.linear_model import Ridge, RidgeCV
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error
import pandas as pd
import os.path


def divide_data_sets():
    data = read_file_pandas('Projeto1/mlNOVA/mlNOVA/X_train.csv')
    #test = read_file_pandas('data_files/X_test.csv')

    idx = range(0,data.shape[0], 257)

    x = data.iloc[idx]
    x = x.drop(columns=['v_x_1', 'v_y_1', 'v_x_2', 'v_y_2', 'v_x_3', 'v_y_3', 'Id'])
    x = pd.DataFrame(np.repeat(x.values, 256, axis=0), columns=x.columns)
    x['t'] = data['t']

    y = data.iloc[data.index.delete(idx)]
    y = y.drop(columns=['v_x_1', 'v_y_1', 'v_x_2', 'v_y_2', 'v_x_3', 'v_y_3', 'Id', 't'])

    x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state = 42, shuffle=True) #testsize era 0.2

    return x_train, x_test, y_train, y_test

def linearRegression(x_train, y_train, x_test, y_test):

    pipeline = Pipeline([
    ('scaler', StandardScaler()),  # Normalizes the features
    ('regressor', LinearRegression())    
    ])
    
    pipeline.fit(x_train, y_train)
    
    # Predict on the test data
    y_pred = pipeline.predict(x_test)
    #y_pred = pipeline.predict()

    print(mean_squared_error(y_test, y_pred))
    
    plot_y_yhat(y_test.to_numpy(), y_pred)
    

def plot_y_yhat(y_test,y_pred, plot_title = "plot"):
    labels = ['x_1','y_1','x_2','y_2','x_3','y_3']
    MAX = 500
    if len(y_test) > MAX:
        idx = np.random.choice(len(y_test),MAX, replace=False)
    else:
        idx = np.arange(len(y_test))
    plt.figure(figsize=(10,10))


    for i in range(6):
        x0 = np.min(y_test[idx,i])
        x1 = np.max(y_test[idx,i])
        plt.subplot(3,2,i+1)
        plt.scatter(y_test[idx,i],y_pred[idx,i])
        plt.xlabel('True '+labels[i])
        plt.ylabel('Predicted '+labels[i])
        plt.plot([x0,x1],[x0,x1],color='red')
        plt.axis('square')
    plt.savefig(plot_title+'.pdf')
    plt.show()
    plt.savefig('baseline.pdf')

def polynomial_regression(x_train, y_train, x_test, y_test):
    
    print("ridge2 -> mean_squared_error")
    ridge2 = RidgeCV()
    ridge2.fit(x_train, y_train)             # Fit a ridge regression on the training data
    pred2 = ridge2.predict(x_test)           # Use this model to predict the test data
    print("x.cols " + str(x.columns.__len__) )
    #print(pd.Series(ridge2.coef_, index = x.columns)) # Print coefficients
    #print("r2 coefs -> " + str(ridge2.coef_) + " x.cols -> " + x.columns)
    print(mean_squared_error(y_test, pred2))          # Calculate the test MSE
    
    
    smaller_x_train, smaller_x_test, smaller_y_train, smaller_y_test = train_test_split(x_test, y_test, test_size=0.2, random_state = 42, shuffle=True)


    validate_poly_regression(smaller_x_train, smaller_y_train, smaller_x_test, smaller_y_test, degree= 5)

    #pipeline = Pipeline([('scaler', StandardScaler()), ('regressor', LinearRegression())])

    
    #print("X_test -> ")
    #print(x_test)


def validate_poly_regression(x_train, y_train, x_val, y_val, degree=1 , regressor=None, max_features=None): #degrees=range(1,15)
    
    #print("degree = " + str(degrees))
    pipeline = Pipeline([
    ('scaler', PolynomialFeatures(degree = degree)),  # Normalizes the features
    ('regressor', RidgeCV(alphas = [4])) #LinearRegression()   
    ])  
    
    pipeline.fit(x_train, y_train)
    
    y_pred = pipeline.predict(x_val)
    
    print("n of features = " + str(pipeline['scaler'].n_output_features_))
    print("mean_squared_error = " + str(mean_squared_error(y_val, y_pred)))   

    #y_pred = pipeline.predict(X_to_test)
    
    plot_y_yhat(y_val.to_numpy(), y_pred)


def read_file_pandas(path):
    if path.endswith('.csv'):
        return pd.read_csv(path)
    elif path.endswith('.tsv'):
        return pd.read_csv(path, sep='\t')
    elif path.endswith('.xls'):
        return pd.read_excel(path)
    else:
        raise ValueError('File format not supported')

x_train, x_test, y_train, y_test = divide_data_sets()

linearRegression(x_train, y_train, x_test, y_test)
#polynomial_regression(x_train, y_train, x_test, y_test)