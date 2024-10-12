import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import LinearRegression
from sklearn.linear_model import Ridge, RidgeCV
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error
import pandas as pd
import seaborn as sns


def divide_data_sets():
    data = read_file_pandas('mlNOVA/X_train.csv')
    #test = read_file_pandas('data_files/X_test.csv')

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

    #return train_val_test_split(x, y, 0.9, 0.05)
    x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.1, shuffle=True) 
    x_train, x_test, y_train, y_test = train_test_split(x_test, y_test, test_size=0.1, shuffle=True)
    return x_train, x_test, y_train, y_test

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

def linearRegression(x_train, y_train, x_test, y_test):

    pipeline = Pipeline([
    ('scaler', StandardScaler()),  # Normalizes the features
    ('regressor', LinearRegression())    
    ])
    
    pipeline.fit(x_train, y_train)
    
    # Predict on the test data
    y_pred = pipeline.predict(x_test)
    #y_pred = pipeline.predict()

    print(get_score(y_test, y_pred))
    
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

def validate_poly_regression(x_train, y_train, x_val, y_val, isRidge, degree , regressor=None, max_features=None): #degrees=range(1,15)
    
    if isRidge:
        ridge2 = RidgeCV()
        reg = ridge2.fit(x_train, y_train)             # Fit a ridge regression on the training data
        y_pred = ridge2.predict(x_val)  
        get_score(y_val, y_pred)
        
        test_score = reg.score(x_train, y_train)
        val_score = reg.score(x_val, y_val)
        
        print("reg test score = " + str(test_score) + " reg val score = " + str(val_score))
        
        plot_y_yhat(y_val.to_numpy(), y_pred)
        
        
    else:
        #print("degree = " + str(degrees))
        pipeline = make_pipeline(PolynomialFeatures(degree), RidgeCV(alphas = [1**-4, 1**-3, 1**-2,1**-1]))
        
        reg = pipeline.fit(x_train, y_train)
        
        y_pred = pipeline.predict(x_val)
        
        test_score = reg.score(x_train, y_train)
        val_score = reg.score(x_val, y_val)
        
        print("reg test score = " + str(test_score) + " reg val score = " + str(val_score))
        
        print("n of features = " + str(pipeline.named_steps.polynomialfeatures.n_output_features_))
        get_score(y_val, y_pred)
        #print("mean_squared_error = " + str(mean_squared_error(y_val, y_pred)))   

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

def get_score(actual, predicted):
    mse = mean_squared_error(actual, predicted)
    rmse = (mse)**(1/2)
    # Print the RMSE
    print("The calculated Root Mean Square Error (RMSE) is: " + str(rmse))
    
    #acc_score = accuracy_score(actual, predicted) 
    #print('accuracy score : ', acc_score)

#x_train, x_val, x_test, y_train, y_val, y_test = divide_data_sets()
x_train, x_test, y_train, y_test = divide_data_sets()

#linearRegression(x_train, y_train, x_test, y_test)
isRidge = False
validate_poly_regression(x_train, y_train, x_test, y_test, isRidge, 6)