import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import LinearRegression
from sklearn.linear_model import Ridge, RidgeCV
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error
from sklearn.metrics import accuracy_score 
import pandas as pd
import os.path
import seaborn as sns


def divide_data_sets():
    data = read_file_pandas('data_files/X_train.csv')
    test = read_file_pandas('data_files/X_test.csv')
    
    #corr = data.corr()
    #sns.heatmap(corr,annot=True)

    idx = range(0,data.shape[0], 257)

    x = data.iloc[idx]
    x = x.drop(columns=['v_x_1', 'v_y_1', 'v_x_2', 'v_y_2', 'v_x_3', 'v_y_3', 'Id'])
    x = pd.DataFrame(np.repeat(x.values, 256, axis=0), columns=x.columns)
    x['t'] = data['t']

    y = data.iloc[data.index.delete(idx)]
    y = y.drop(columns=['v_x_1', 'v_y_1', 'v_x_2', 'v_y_2', 'v_x_3', 'v_y_3', 'Id', 't'])
    #print(y)
    
    sns.pairplot(x.sample(200), kind="hist")

    x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.01, random_state = 42, shuffle=True) #testsize era 0.2
    
    smaller_x_train, smaller_x_test, smaller_y_train, smaller_y_test = train_test_split(x_test, y_test, test_size=0.2, random_state = 42, shuffle=True)

    isRidge = False

    validate_poly_regression(smaller_x_train, smaller_y_train, smaller_x_test, smaller_y_test, isRidge, degree= 5)
    

def plot_y_yhat(y_test,y_pred, plot_title = "plot"):
    print(type(y_test))
    print(type(y_pred))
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


def validate_poly_regression(x_train, y_train, x_val, y_val, isRidge, degree=1 , regressor=None, max_features=None): #degrees=range(1,15)
    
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
        pipeline = make_pipeline(PolynomialFeatures(degree = degree), RidgeCV(alphas = [1,2,3,4,5,10,50]))
        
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



def get_score(actual, predicted):
    mse = mean_squared_error(actual, predicted)
    rmse = (mse)**(1/2)
    # Print the RMSE
    print("The calculated Root Mean Square Error (RMSE) is: " + str(rmse))
    
    #acc_score = accuracy_score(actual, predicted) 
    #print('accuracy score : ', acc_score)

def read_file_pandas(path):
    if path.endswith('.csv'):
        return pd.read_csv(path)
    elif path.endswith('.tsv'):
        return pd.read_csv(path, sep='\t')
    elif path.endswith('.xls'):
        return pd.read_excel(path)
    else:
        raise ValueError('File format not supported')


divide_data_sets()