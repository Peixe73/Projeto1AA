import numpy as np
import matplotlib.pyplot as plt
import scipy
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import LinearRegression
from sklearn.neighbors import  KNeighborsRegressor
from sklearn.linear_model import Ridge, RidgeCV
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error
import pandas as pd
import seaborn as sns
import time


def divide_data_sets():
    data = read_file_pandas('mlNOVA/X_train.csv')

    #sns.pairplot(data.sample(200), kind="hist")
    #corr = data.corr()
    #sns.heatmap(corr,annot=True)

    idx = range(0,data.shape[0], 257)

    #r1X, r1Y, r2X, r2Y, r3X, r3Y = calculateR(data)
    #data = data.assign(r1X=r1X)
    #data = data.assign(r1Y=r1Y)

    x = data.iloc[idx]
    x = x.drop(columns=['v_x_1', 'v_y_1', 'v_x_2', 'v_y_2', 'v_x_3', 'v_y_3', 'Id'])
    x = pd.DataFrame(np.repeat(x.values, 256, axis=0), columns=x.columns)
    x['t'] = data['t']

    y = data.iloc[data.index.delete(idx)]
    y = y.drop(columns=['v_x_1', 'v_y_1', 'v_x_2', 'v_y_2', 'v_x_3', 'v_y_3', 'Id', 't'])

    #return train_val_test_split(x, y, 0.9, 0.05)

    #print("Percentage of Data: 10%")
    #x_train, x_val, y_train, y_val = train_test_split(x, y, test_size=0.1, shuffle=True)
    #x_train, x_val, y_train, y_val = train_test_split(x_val, y_val, test_size=0.9, shuffle=True)

    print("Percentage of Training Data: 90%")
    print("Percentage of Validation Data: 10%")
    x_train, x_val, y_train, y_val = train_test_split(x, y, test_size=0.9, shuffle=True)
    #x_val, x_test, y_val, y_test = train_test_split(x_val, y_val, test_size=0.5, shuffle=True)
    #return x_train, x_val, x_test, y_train, y_val, y_test
    return x_train, x_val, y_train, y_val

def train_val_test_split(x, y, train_size, val_size):
    trajectories = int(x.shape[0]/257)

    #x
    train_set_size = int(trajectories*train_size)
    idx_train = range(0, train_set_size*257, 1)
    x_train = x.iloc[idx_train]
    y_train = y.iloc[idx_train]
    print(x_train)
    print(y_train)

    val_set_size = int(trajectories*val_size)
    idx_val = range(train_set_size*257, (train_set_size + val_set_size)*257, 1)
    x_val = x.iloc[idx_val]
    y_val = y.iloc[idx_val]
    print(x_val)
    print(y_val)

    idx_test = range((train_set_size + val_set_size)*257, trajectories*257, 1)
    x_test = x.iloc[idx_test]
    y_test = y.iloc[idx_test]
    print(x_test)
    print(y_val)

    return x_train, x_val, x_test, y_train, y_val, y_test

def linearRegression(x_train, y_train, x_val, y_val, x_test, y_test):

    print("Linear Regression")
    start_time = time.time()

    pipeline = Pipeline([
    ('scaler', StandardScaler()),  # Normalizes the features
    ('regressor', LinearRegression())
    ])

    pipeline.fit(x_train, y_train)

    # Predict on the validation data
    y_validation_pred = pipeline.predict(x_val)

    # Predict on the test data
    #y_test_pred = pipeline.predict(x_test)
    #y_pred = pipeline.predict()

    print("Validation Score:")
    get_score(y_val, y_validation_pred)
    #print("Test Score:")
    #get_score(y_test, y_test_pred)

    end_time = time.time()
    print("--- Elapsed %s seconds to train the linear model---" % (end_time - start_time))

    plot_y_yhat(y_val.to_numpy(), y_validation_pred)

    return pipeline


def y_test_csv(model,x_test, y_test,file_name):
    y_test_pred = model.predict(x_test)
    y_test_pred = pd.DataFrame(y_test_pred).rename(columns={0:'x_1',1:'y_1',2:'x_2',3:'y_2',4:'x_3',5:'y_3'})
    get_score(y_test, y_test_pred)
    y_test_pred.index.name = 'id'

    y_test_pred.to_csv(file_name)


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

def validate_poly_regression(x_train, y_train, x_val, y_val, degree , regressor=None, max_features=None): #degrees=range(1,15)

    print("Polynomial Regression")

    start_time = time.time()

    pipeline = make_pipeline(PolynomialFeatures(degree), RidgeCV(alphas = [1**-4, 1**-3, 1**-2,1**-1]))

    reg = pipeline.fit(x_train, y_train)

    # Predict on the validation data
    y_validation_pred = pipeline.predict(x_val)

    print("Degree = " + str(degree))
    get_score(y_val, y_validation_pred)

    test_score = reg.score(x_train, y_train)
    val_score = reg.score(x_val, y_val)

    print("reg test score = " + str(test_score) + " reg val score = " + str(val_score))

    print("n of features = " + str(pipeline.named_steps.polynomialfeatures.n_output_features_))

    end_time = time.time()
    print("--- Elapsed %s seconds to train the polynomial model---" % (end_time - start_time))

    #sns.pairplot(y_val, kind="hist")
    plot_y_yhat(y_val.to_numpy(), y_validation_pred)
    #y_test.to_csv('polynomial_submission.csv',index=False)
    return pipeline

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

def get_score(actual, predicted):
    mse = mean_squared_error(actual, predicted)
    rmse = np.sqrt(mse)
    # Print the RMSE
    print("The calculated Root Mean Square Error (RMSE) is: " + str(rmse))

    #acc_score = accuracy_score(actual, predicted)
    #print('accuracy score : ', acc_score)

def calculateR (data):
    gravConst = scipy.constants.G

    colX1 = data['x_1']
    colY1 = data['y_1']
    colX2 = data['x_2']
    colY2 = data['y_2']
    colX3 = data['x_3']
    colY3 = data['y_3']

    r1X = []
    r1Y = []
    r2X = []
    r2Y = []
    r3X = []
    r3Y = []

    for i in range(len(colX1)):
        r1X.append(calculateRi(colX1, colX2, colX3, gravConst, i))
        r1Y.append(calculateRi(colY1, colY2, colY3, gravConst, i))
        r2X.append(calculateRi(colX2, colX1, colX3, gravConst, i))
        r2Y.append(calculateRi(colY2, colY1, colY3, gravConst, i))
        r3X.append(calculateRi(colX3, colX1, colX2, gravConst, i))
        r3Y.append(calculateRi(colY3, colY1, colY2, gravConst, i))

    return r1X, r1Y, r2X, r2Y, r3X, r3Y

def calculateRi(col1, col2, col3, gravConst, i):
    r1r2V = col1[i] - col2[i]
    r1r3V = col1[i] - col3[i]
    r1r2Div = 0
    r1r3Div = 0

    if (r1r2V) != 0: 
        r1r2Div = -1 * gravConst * (r1r2V / (r1r2V ** 3))

    if (r1r3V) != 0: 
        r1r3Div = -1 * gravConst * (r1r3V / (r1r3V ** 3)) 

    r1 = r1r2Div + r1r3Div

    return r1

#x_train, x_val, x_test, y_train, y_val, y_test = divide_data_sets()
x_train, x_val, y_train, y_val = divide_data_sets()

#X_TEST = read_file_pandas('mlNOVA/X_test.csv').set_index('Id').rename(columns={'x0_1':'x_1','y0_1':'y_1','x0_2':'x_2','y0_2':'y_2','x0_3':'x_3','y0_3':'y_3'})
#linear_regression = linearRegression(x_train, y_train, x_val, y_val, x_test, y_test)
#y_test_csv(linear_regression,X_TEST,'baseline-model.csv')

test_data = read_file_pandas('mlNOVA/X_test.csv')
X_TEST = test_data.set_index('Id').rename(columns={'x0_1':'x_1','y0_1':'y_1','x0_2':'x_2','y0_2':'y_2','x0_3':'x_3','y0_3':'y_3'})
Y_TEST = X_TEST.copy().drop(columns=['t'])
poly_regression = validate_poly_regression(x_train, y_train, x_val, y_val, 5)
y_test_csv(poly_regression,X_TEST, Y_TEST,'polynomial_submission.csv')
validate_poly_regression(x_train, y_train, x_val, y_val, 3)

#test_data = read_file_pandas('mlNOVA/X_test.csv')
#X_TEST = test_data.set_index('Id').rename(columns={'x0_1':'x_1','y0_1':'y_1','x0_2':'x_2','y0_2':'y_2','x0_3':'x_3','y0_3':'y_3'})
#Y_TEST = X_TEST.copy().drop(columns=['t'])
#knn_regression = validate_knn_regression(x_train, y_train, x_val, y_val)
#y_test_csv(knn_regression,X_TEST, Y_TEST,'knn_submission.csv')


