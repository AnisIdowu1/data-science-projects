"""Objective of Assesment: Data Processing, Feature Extraction and Modelling of Social media data.
Goal: Infer the income of the test users by defining features and build a model using given train data.
Given csv files: train_data.csv and test_data.csv
"""
#%% Import all Required Packages
import pandas as pd
from ast import literal_eval
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from tensorflow.keras.layers import Dense, Dropout, Input, ReLU, Conv1D, Flatten
from tensorflow.keras.models import Model
from tensorflow.keras import callbacks
from tensorflow.keras import regularizers
import pylab
import tensorflow as tf
import os

seed=50
os.environ['PYTHONHASHSEED']=str(seed)
np.random.seed(seed)
np.random.seed(seed)
tf.random.set_seed(seed)
os.environ['TF_DETERMINISTIC_OPS'] = '1'
#%% Read the train and test csvs
df_train=pd.read_csv('data/training_set.csv') # reading the csv file of the training data
df_test=pd.read_csv('data/test_set.csv') # reading the csv of the testing data
#%% checking the train and test csvs
#This is to confirm all the information given for the assesment
print('train fields:',df_train.columns) # checking the fields in df_train
print('test fields:', df_test.columns) # checking the fields in the df_test
print('train data size:', df_train.shape) # get the size of the df_train
print('test data size:', df_test.shape) # get the size of df_test
print('Number of fields in train_data:', df_train.columns.nunique())
print('Number of fields in test_data:', df_test.columns.nunique())
print(df_train.head()) # print the first five rows of the df_train
#%% Data Cleaning and checking fields data types
# Checking that there is no NAN in df_train and df_test
print(df_train.isnull().values.any())
print(df_test.isnull().values.any())
#There is no NAN in both df_train and df_test
# Hence, no need to check each NAN in each column
# Both test and train data frames does no require handling NAN

#Checking the data types
print(df_train.info())
print(df_test.info())
# The friend_list is an object and each is a list

#%% Data Explorative Analysis using df_train (10K samples) 
#This to check the correlation between the income(target)
# and the other features (id, age)

sns.set_style('darkgrid')
sns.pairplot(df_train.sample(10000, random_state=42), hue='income', height=3)
plt.show()

#Observation
# From the both plots, can be seen that the income and age follows..
# gauissian distribution but the id number not as much.
# By Normalization or standardisation of data, less gaussian data can 
# be made closer to gaussian distribution. 
# friends_list field not plotted because it is an object
#%% Determination of input and Output features
#Feature Selection
# input features: 
#1. age: How old one is,ay influence the amount of income contributed to a user.
# Most aged folks are working class and hence, have more i. ncome
#2. Number of friends_id(friends_num): The number of friends that follows a user can 
# determine the income. The more the people, the more income. The power
#of population or crowd or shows how influential the person is.
#3. Enginerred features, #NoTE:In the later part, I engineered more features
#%% Data Processing and Feature Extraction
#return the length of each friends_list per user 
def return_len(fri_list):
    L=len(fri_list)
    return L

# #Function to extract x_train and x_test
#Create the NFL colulm: NFL is  field that returns
#Number of frinds_ids/friends a user have
#Using two features: age and NFL
def features_extract(df):
    df=df.filter(['id','age', 'friends_list']) # get the df of the inp_field
    df['friends_list']=df['friends_list'].map(lambda x:list(literal_eval(x)))
    df['friends_num']=df['friends_list'].apply(return_len) 
    feat_inp=['age','friends_num']
    df=df.filter(feat_inp)
    return df

Df_train=features_extract(df_train)
Df_test=features_extract(df_test)
y_train=df_train.income.values

#y_test: To be predicted from trained model
from itertools import combinations
def apply_feature_engineering(df):
    """Apply feature engineering to a dataframe."""
    #Bivariarte combinations
    columns_list=df.columns
    interactions=list(combinations(columns_list, 2))
    print(interactions) # [('age', 'friends_num')]
    df['age_FN']=df['age']*df['friends_num']

    #Statisitical combinations
    df['feat_mean']=df.loc[:, ['age','friends_num']].mean(axis=1)
    df['feat_std']=df.loc[:, ['age','friends_num']].std(axis=1)

    #Average Age: Age/Number of friends
    df['age_frnd_ratio']=df['age']/df['friends_num']

    #Polynomial Combination
    df['feat_polysum'] = df['age'] ** 2 +  df['friends_num'] ** 2
    
    return df

Df_train=apply_feature_engineering(Df_train)
Df_test=apply_feature_engineering(Df_test)

print(Df_train.columns)
print(Df_train.head())
print(Df_train.shape)
#%%Data Visulaization for engineeered features and income
# Using 10K samples
df_plt=Df_train.copy()
df_plt['income']=y_train

sns.set_style('darkgrid')
sns.pairplot(df_plt.sample(10000, random_state=42), hue='income', height=3)
plt.show()
#%% convert Df into numpy array
x_train=Df_train.to_numpy()
x_test=Df_test.to_numpy()
#%%Feature Scaling: Using Normalization
#applied to both x_train and x_test 
x_train=(x_train-np.min(x_train))/(np.max(x_train)- np.min(x_train))
x_test=(x_test-np.min(x_test))/(np.max(x_test)- np.min(x_test))
#%% Split x_train to train and Validation datasets 
# hence needs validation dataset : 80%: train and 20%: validation
X_train, X_val, Y_train, Y_val=train_test_split(x_train,y_train, 
                            test_size=0.2, random_state=42)
print('done')
#%% Determination of learning Algorithms
#Deep learnig approach should be better than...
#statistical based machine learning approach
#Hence, I would explore, stacked autoencoders and
# One dimensional convolutional neural network with encoders

# Using stacked encoders: stack_enc
def stack_encoders(input_shape):
    layer1=Dense(512,activity_regularizer=regularizers.l2(0.000001))(input_shape)
    layer1=ReLU()(layer1)
    layer1=Dropout(0.2)(layer1)
    layer2=Dense(512,activity_regularizer=regularizers.l2(0.000001))(layer1)
    layer2=ReLU()(layer2)
    layer2=Dropout(0.2)(layer2)
    output_layer=Dense(1, activity_regularizer=regularizers.l2(0.000001))(layer2)
    model = Model(input_shape, output_layer)
    return model

#Using Conv1D with encoders: conv_encs
def stack_conv_enc(input_shape):
    x=Conv1D(32, 2,activation="relu")(input_shape)
    x=Flatten()(x)
    x=Dense(64, activation="relu", activity_regularizer=regularizers.l2(0.000001))(x)
    output_layer=Dense(1,activity_regularizer=regularizers.l2(0.000001))(x)
    model = Model(input_shape, output_layer)
    return model
#%% Indicate which models to use and get the model
# model_use='stack_enc'
model_use='conv_encs'

if model_use=='stack_enc':
   inp_shape = Input(X_train.shape)
   model=stack_encoders(inp_shape)
else:
     inp_shape=Input((X_train.shape[1],1))
     model=stack_conv_enc(inp_shape)
print(model.summary()) # prints the model summary
#%% Compiling the model
#Setting model parameters
n_epoch=50  # number of epochs
batch_size=16 # bach_size
learning_rate=0.001

#Using ADAM optimizer
adam=tf.keras.optimizers.Adam(
    learning_rate=learning_rate,
    amsgrad=False)

# amsgrad: Boolean. Whether to apply AMSGrad variant of this 
# algorithm from the paper "On the Convergence of Adam and beyond".

model.compile(loss='mse',
              optimizer=adam,
              metrics=['mse'])
#%%#Training the model
#Set earling stopping of pateince of 2 to prevent overfitiing
early_stopping=callbacks.EarlyStopping(monitor='val_loss',
                              min_delta=0,
                              patience=5,
                              verbose=0, mode='auto')

#save best model
modelcheckpoint=callbacks.ModelCheckpoint(filepath='best_model.h5',
                                monitor='val_loss',
                                save_best_only=True)

callbacks_list=[early_stopping, modelcheckpoint]

#Reshape X_train, X_val, and X_test for stack_conv_enc
def reshape(x):
    out = x.reshape(x.shape[0], x.shape[1], 1)
    return out

if model_use=='stack_enc':
   history=model.fit(X_train, Y_train,batch_size=batch_size, epochs=n_epoch,
                  verbose=1,validation_data=(X_val, Y_val),
                  callbacks=callbacks_list)
else:
    history=model.fit(reshape(X_train), Y_train,batch_size=batch_size,
                      epochs=n_epoch,verbose=1,
                      validation_data=(reshape(X_val), Y_val),
                      callbacks=callbacks_list)
#%% Plotiing Training/Validation loss against epochs                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                            
p=history.history['loss']
e=list(range(1,len(p)+1))
c=history.history['val_loss']
pylab.plot(e,p,'b', linewidth=2.0, label='training loss')
pylab.plot(e,c,'r', linewidth=2.0, label='validation loss')
pylab.xlabel('Epochs')
pylab.ylabel('Loss')
pylab.legend()
pylab.show()
#%% Evaluating the model
#load best model   
#from tensorflow.keras import load_model
from sklearn.metrics import r2_score
mod=tf.keras.models.load_model('best_model.h5')

# Reshape validation data for conv_encs model
if model_use=='conv_encs':
    X_val_eval = reshape(X_val)
else:
    X_val_eval = X_val

score = mod.evaluate(X_val_eval, Y_val, verbose=0)
ypred_val=mod.predict(X_val_eval)
print('Val loss loss:', score[0])
print('Val MSE:', score[1])
print('Val RMSE:',np.sqrt(score[1]))
R2_score=r2_score(Y_val, ypred_val)
print('R2 Score:',R2_score) #99%. 
#%% plot the ypred and y_val
ypred=mod.predict(X_val_eval)
x_ax = range(len(ypred))
plt.scatter(x_ax, Y_val, s=5, color="blue", label="original")
plt.plot(x_ax, ypred, lw=0.8, color="red", label="predicted")
plt.legend()
plt.show()
#%%Predicting the Income
# Reshape test data for conv_encs model
if model_use=='conv_encs':
    x_test_pred = reshape(x_test)
else:
    x_test_pred = x_test

y_test = mod.predict(x_test_pred)
y_test=list(y_test.reshape(-1))
print(len(y_test))
#%% Reporting Format and output in output.csv
id_lists=df_test.id.values.tolist()
df_output=pd.DataFrame({'id': id_lists, 'inferred_income':y_test})
print(df_output.columns)
print(df_output.head())
print(df_output.shape)
df_output.to_csv('output.csv', index=False)
#%% #Checking if csv is properly saved
df_output_new=pd.read_csv('output.csv')
print(df_output.head())
#%% END OF THE CODE
# stack_encs
# Val loss loss: 25741.669921875
# Val MSE: 20803.7734375
# Val RMSE: 144.2351324660535
# R2 Score: 0.999985019945935

#con_encs
# Val loss loss: 5075.158203125
# Val MSE: 127.92105102539062
# Val RMSE: 11.310218876104503
# R2 Score: 0.9999999078886553

