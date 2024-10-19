import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, GroupShuffleSplit
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import LinearRegression
from sklearn.linear_model import Ridge, RidgeCV, LassoCV
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import  KNeighborsRegressor
from sklearn.metrics import mean_squared_error
import pandas as pd
import seaborn as sns
import time


def divide_data_sets(train_size, val_size):
    data = read_file_pandas('mlNOVA/X_train.csv')

    #sns.pairplot(data.sample(200), kind="hist")
    #corr = data.corr()
    #sns.heatmap(corr,annot=True)

    idx = range(0,data.shape[0], 257)

    x = data.iloc[idx]
    x = x.drop(columns=['v_x_1', 'v_y_1', 'v_x_2', 'v_y_2', 'v_x_3', 'v_y_3', 'Id'])
    x = pd.DataFrame(np.repeat(x.values, 256, axis=0), columns=x.columns)
    x['t'] = data['t']

    y = data.iloc[data.index.delete(idx)]
    y = y.drop(columns=['v_x_1', 'v_y_1', 'v_x_2', 'v_y_2', 'v_x_3', 'v_y_3', 'Id', 't'])

    print(f"Percentage of Training Data: {train_size*100}%")
    print(f"Percentage of Validation Data: {val_size*100}%")
    print(f"Percentage of Test Data: {(1-train_size-val_size)*100}%")
    x_train, x_temp, y_train, y_temp = train_test_split(x,y,train_size=train_size)
    x_val, x_test, y_val, y_test= train_test_split(x_temp,y_temp,train_size=val_size/(1-trai

    return x_train, x_val, x_test, y_train, y_val, y_test

def validate_knn_regression(x_train, y_train, x_val, y_val, k=30):
    print("K-Nearest Neighbors Regressor")

    start_time = time.time()

    pipeline = make_pipeline(KNeighborsRegressor(n_neighbors=k))

    pipeline.fit(x_train, y_train)

    y_validation_pred = pipeline.predict(x_val)

    print("Number of Neighbors = " + str(k))
    get_score(y_val, y_validation_pred)

    end_time = time.time()
    print("--- Elapsed %s seconds to train the KNN model---" % (end_time - start_time))

    plot_y_yhat(y_val.to_numpy(), y_validation_pred)

    return pipeline


def read_file_pandas(path):
    if path.endswith('.csv'):
        return pd.read_csv(path)
    elif path.endswith('.tsv'):
        return pd.read_csv(path, sep='\t')
    elif path.endswith('.xls'):
        return pd.read_excel(path)
    else:
        raise ValueError('File format not supported')

def rmse(y, y_pred):
    return np.sqrt(mean_squared_error(y,y_pred))

def get_score(actual, predicted):
    mse = mean_squared_error(actual, predicted)
    rmse = np.sqrt(mse)
    # Print the RMSE
    print("The calculated Root Mean Square Error (RMSE) is: " + str(rmse))

x_train, x_val, x_test, y_train, y_val, y_test = divide_data_sets(0.8,0.1)

test_data = read_file_pandas('mlNOVA/X_test.csv')
X_TEST = test_data.set_index('Id').rename(columns={'x0_1':'x_1','y0_1':'y_1','x0_2':'x_2','y0_2':'y_2','x0_3':'x_3','y0_3':'y_3'})

##Linear Regression
#linear_regression = linearRegression(x_train, y_train, x_val, y_val, x_test, y_test)
#y_test_csv(linear_regression,test_data,'baseline-model.csv')

##Polynomial Regression
#Sample 1%
#x_train_1p, x_val_1p, x_test_1p, y_train_1p, y_val_1p, y_test_1p = divide_data_sets(0.01,0.5)

#Train our model
#poly_reg, poly_reg_rmse = validate_poly_regression(x_train_1p, y_train_1p, x_val_1p, y_val_1p, range(1,6), RidgeCV(alphas=[1**-4, 1**-3, 1**-2,1**-1]))

#Evaluate how good the model is
#y_pred = poly_reg.predict(x_test_1p)
#print('The test error of poly_reg is: ', rmse(y_pred,y_test_1p))

#Create submission file
#y_test_csv(poly_reg,test_data,'polynomial_submission.csv')

##KNN
#Train the model
knn_regression = validate_knn_regression(x_train, y_train, x_val, y_val)

#Evaluate how good the model is
y_pred = knn_regression.predict(x_test)
print('The test error of KNN is: ', rmse(y_pred,y_test))

#Create submission file
y_test_csv(knn_regression,X_TEST,'knn_submission.csv')
                                                                                      

