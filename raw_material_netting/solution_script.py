"""
Raw Material Netting Exercise - Supply Chain Optimization

This script implements material planning algorithms for efficient raw material allocation and cost reduction.
It demonstrates data analysis, text processing, and optimization techniques for supply chain management.

Author: Animasahun Idowu Oluwaseun
Date: October 2022

"""
#%% import required packages
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import MinMaxScaler
from sklearn import tree
from sklearn.metrics import accuracy_score
from sklearn.tree import DecisionTreeRegressor
from collections import Counter 
import nltk

# Ensure NLTK data is available
try:
    nltk.corpus.stopwords.words('english')
except LookupError:
    nltk.download('stopwords')
    
try:
    nltk.WordNetLemmatizer()
except LookupError:
    nltk.download('wordnet')
#%% Read all the sheets in Lineverge - Raw Material Netting Exercise - Input Data.xlsx
"""
The input data excel contains three sheets and hence three dataframes:
-df_fgo: Dataframe of New Finished Goods Orders
-df_bom: Dataframe of Bill of Materials
-df_rmp: Dataframe of Raw Material Positions
"""
input_data_file='Raw Material Netting Exercise - Input Data.xlsx'
df_fgo = pd.read_excel(input_data_file, 'Finished Goods Orders', engine='openpyxl')
df_bom = pd.read_excel(input_data_file, 'Bill of Materials', engine='openpyxl')
df_rmp = pd.read_excel(input_data_file, 'Raw Material Positions', engine='openpyxl')

#%% Checking the dataframes of the input data
#checking the columns in each dataframe
print('df_fgo fields:',df_fgo.columns) #3 columns
print('df_bom fields:',df_bom.columns) #4 columns
print('df_rmp fields:',df_rmp .columns) #7 columns

#check the shape of each dataframes
print('df_fgo size:', df_fgo.shape) # (852, 3)
print('df_bom size:', df_bom.shape) # (7538, 4)
print('df_rmp size:', df_rmp.shape) # (13309, 7)

#Check the five elements in each data frame
print(df_fgo.head())
print(df_bom.head())
print(df_rmp.head())

#%% EXERCISE 1: EXTRACTION OF BOM FOR THE NEW FINISHED ORDERS
# Task 1: Identify the raw material components of each product in the Finished Goods
#Orders spreadsheet by joining with the Bill of Materials spreadsheet.
#%%Joining the the df_fgo with df_bgo
#The joining is done using the common column, "Product#' 
df_fgo_bom=pd.merge(df_fgo, df_bom, how='left', on='Product#')
print(df_fgo_bom.columns) # shows the new columns
print(df_fgo_bom.info()) # shows the columns with non-null elements(3 with 370 non-null elements)

#%%Joining the the df_fgo_bom with df_rmp
#Can we obtain some raw materials positions in df_rmp for some products in df_fgo?
#The joining is done using the common column, "Raw Material Description ' 
#There is a need to preprocess the column, "Raw Material Description ' before joining

#Convert the 'Raw Material Description' to strs in both df_fgo and df_rmp
df_fgo_bom['Raw Material Description']=df_fgo_bom['Raw Material Description'].astype(str)
df_rmp['Raw Material Description']=df_rmp['Raw Material Description'].astype(str)

#This removes punctuations and lowers the text
def simplify_text(text):
    for punctuation in ['.', ',', '!', '?', '"']:
        text = text.replace(punctuation, '')
    return text.lower()

#removing stopwords
def get_content(tokens):
    stopwords = nltk.corpus.stopwords.words('english')    
    content = [w for w in tokens if w.lower() not in stopwords]
    return content

#Obtain the root words(stemming/lemmatization)
#It is lematization when the root word is ensured present in a dictionary
#Hence it is more accurate to use wordnet lemmatization
def lemmatize_word(word):
    wnl = nltk.WordNetLemmatizer()
    lemma=wnl.lemmatize(word)
    return lemma

#Function to process the column, "Raw Material Description"
def process_rmd(rmd):
    rmd=simplify_text(rmd) # removes punctuation and lowers text
    rmd=rmd.strip()  #remove spaces between words
    rmd_words=rmd.split() #tokenize text
    rmd_words_without_dup=sorted(set(rmd_words), key=rmd.index) ## remove duplicates
    rmd_rmsw= get_content(rmd_words_without_dup) # remove stopwords
    rmd_lemma=[lemmatize_word(w) for w in rmd_rmsw] #get the lemma of each word
    rmd_new= " ".join(rmd_lemma) # joins two adjacent elements in iterable way
    return rmd_new

#Apply the process_rmd function on df_fgo an df_rmp
df_fgo_bom['Raw Material Description']=df_fgo_bom['Raw Material Description'].apply(process_rmd)
df_rmp['Raw Material Description']=df_rmp['Raw Material Description'].apply(process_rmd)

#Merging the df_fgo with df_rmp using 'Raw Material Description'
df_fgo_bom_rmp=df_fgo_bom.merge(df_rmp,how='left', on='Raw Material Description')
print(df_fgo_bom_rmp.info()) 
print(df_fgo_bom_rmp.shape)

index_list=list(range(1,len(df_fgo_bom_rmp)+1))
df_fgo_bom_rmp['index_new']=index_list
#%% Task 2
# 
# """Create a small algorithm that allocates the order quantity of 
# each product in the Finished Goods Orders spreadsheet to the optimal
# vendor in the Raw Material Positions spreadsheet.
# """
# 
# """
# Features selection for analysis:
# ['Order Number, 'Order Quantity (pairs of shoes)', Raw Material Usage',
# Raw Material Quantity ,'Raw Material Costs', 'Vendor']
# Target features: Raw Material Quantity ,'Raw Material Costs', 'Vendor'
# These target features have rows with NAN. 
# Since we want to predict vendors for all orders, rows with NAN cannot be dropped.
# Target features cannot have same values hence, replacing with the mean of non-null 
# would be inefficient. This because different number of orders cannot have same values for target features.
# """
# 
# #Proposed Approach:
# """
# Systematically replace NAN rows using statistical-based ML approaches to predict:
# a. Raw Material Quantity using ['Order Quantity (pairs of shoes)', 'Raw Material Usage']
# b. Raw Material Costs using ['Order Quantity (pairs of shoes)', 'Raw Material Usage',Raw Material Quantity]
# c. Vendor using ['Order Quantity (pairs of shoes)', 'Raw Material Usage',Raw Material Quantity, Raw Material Costs]
# Note that the Raw Material Quantity and Costs in b-c include predicted values for null values. 
# For each case, additional feaures would be enginered via muti-variable combination. 
# The rows without NAN would be used for training and rows with NAN would be used as the test set.
# Steps (a-b) would be solved using regression algoithm while (c) would solved using classification algorithm
# For steps(a-c), am using Decision Tree. This is because decision tree is most suitable when 
# train_data contains few training instances and number of features are more than number of labels to be predicted.
# The column, "index_new" would be used to concatenate the predicted features in test data with df_fgo_bom_rmp.
# """
#%%
#Step(a): predict Raw Material Quantity using 
#['Order Quantity (pairs of shoes)', 'Raw Material Usage']

df_means=df_fgo_bom_rmp.mean(skipna=True)
rmu_mean=df_means['Raw Material Usage']
df_fgo_bom_rmp['Raw Material Usage'] = df_fgo_bom_rmp['Raw Material Usage'].fillna(rmu_mean)
features_list1=['Order Quantity (pairs of shoes)','Raw Material Usage']

#Feature Processing, Selection and Extraction
def features_extract_a(df):
    df=df.filter(features_list1) # get the df of the inp_field 
    df['oq_rmu']=df['Order Quantity (pairs of shoes)']*df['Raw Material Usage']
    data=df.to_numpy()
    return data

df_traina=df_fgo_bom_rmp.dropna()
y_traina=df_traina['Raw Material Quantity'].values
df_testa=df_fgo_bom_rmp[df_fgo_bom_rmp.isna().any(axis=1)]

x_traina=features_extract_a(df_traina)
x_testa=features_extract_a(df_testa)

#use a simple regression model
modela=DecisionTreeRegressor(random_state=0)
normaliser= MinMaxScaler() 
pipeline=make_pipeline(normaliser, modela)
pipeline.fit(x_traina, y_traina)
y_testa=pipeline.predict(x_testa)

df_testa['Raw Material Quantity']=list(y_testa)
#Returning the predicted 'Raw Material Quantity' with NAN in df_fgo_bom
#This would be done using the index_new column
rmq_index=df_testa.filter(['Raw Material Quantity','index_new']).to_numpy()
for rmq,indx in rmq_index:
    df_fgo_bom_rmp.loc[df_fgo_bom_rmp['index_new']==indx, 'Raw Material Quantity']=rmq

#%% Step(b): predict  Raw Material Costs using 
#['Order Quantity (pairs of shoes)','Raw Material Usage','Raw Material Quantity' ]

features_list2=['Order Quantity (pairs of shoes)','Raw Material Usage', 'Raw Material Quantity']
def features_extract_b(df):
    df=df.filter(features_list2) # get the df of the inp_field 
    df['oq_rmu']=df['Order Quantity (pairs of shoes)']*df['Raw Material Usage']
    df['rmu_rmq']=df['Raw Material Usage']*df['Raw Material Quantity']
    data=df.to_numpy()
    return data

df_trainb= df_fgo_bom_rmp.dropna()
y_trainb=df_trainb['Raw Material Costs'].values
df_testb= df_fgo_bom_rmp[ df_fgo_bom_rmp.isna().any(axis=1)]

x_trainb=features_extract_b(df_trainb)
x_testb=features_extract_b(df_testb)

#use the same model in (a)
normaliser= MinMaxScaler() 
pipeline=make_pipeline(normaliser, modela)
pipeline.fit(x_trainb, y_trainb)
y_testb=pipeline.predict(x_testb)

df_testb['Raw Material Costs']=list(y_testb)

#Returning the predicted 'Raw Material Cost' with NAN in df_fgo_bom
#This would be done using the index_new column
rmq_index=df_testb.filter(['Raw Material Costs','index_new']).to_numpy()
for rmc,indx in rmq_index:
     df_fgo_bom_rmp.loc[ df_fgo_bom_rmp['index_new']==indx, 'Raw Material Costs']=rmc

#%% Step(c): Predict Vendor using ['Order Quantity (pairs of shoes)', 'Raw Material Usage',
# Raw Material Quantity, Raw Material Costs]
#Classification problem 

features_list3=['Order Quantity (pairs of shoes)','Raw Material Usage',
               'Raw Material Quantity','Raw Material Costs', 'Vendor', 'index_new']

df_fgo_with_bom_new= df_fgo_bom_rmp.filter(features_list3)
print(df_fgo_with_bom_new.head())

df_train=df_fgo_with_bom_new.dropna()
df_test=df_fgo_with_bom_new[df_fgo_with_bom_new.isna().any(axis=1)]

#Predict the vendors for the products without vendors in test data 
#encoding the vendors in df_train as integers
ven_train=df_train.Vendor.unique()[:, np.newaxis]
ven_len=len(ven_train)
print('length of vendors in df_train:', ven_len)
ven_train_enc=np.array(list(range(1,ven_len+1)))[:, np.newaxis]
vendors=np.concatenate((ven_train,ven_train_enc),axis=1)

for ven, ven_enc in vendors:
    df_train.loc[   df_train['Vendor']==ven, 'Vendor_enc']=ven_enc
df_train['Vendor_enc']=df_train['Vendor_enc'].astype(int) 

#%%Data Visualization/Data Explorative Analysis of the df_train
sns.set_style('darkgrid')
sns.pairplot(df_train.sample(df_train.shape[0],random_state=42), hue='Vendor_enc', height=3,diag_kws={"hue": None, "color": ".2"})
plt.show() 

#Comments
#The diagonal shows the dstribution of the features against the Vendor_enc
#Almost all the features have guassian-like distribution: hence ML algorithms should be suitable
#Also the scatter plots shows some separability betwen features. 
#Hence, more confidence in using these features to predict suible vendors for orders. 

#%% Data Engineering and Extraction for venodr prediction for orders
ini_feats=['Order Quantity (pairs of shoes)','Raw Material Usage',
               'Raw Material Quantity','Raw Material Costs']
y_train=df_train.Vendor_enc.values

"""
Function extract and engineer additional features
rmu_rmq_feat: Raw Material Quantity*Raw Material Usage
rmq_rmc_feat: Raw Material Quantity* Raw Material Costs
oq_rmq_feat: Order Quantity (pairs of shoes)*Raw Material Quantity
oq_rmc_feat: Order Quantity (pairs of shoes)*Raw Material Costs
mean_feat: mean of the features in ini_feats
std_feat: 
"""

def features_extract_c(df):
    df=df.filter(ini_feats) # get the df of the inp_field 
    df['rmu_rmq_feat']=df['Raw Material Quantity']*df['Raw Material Usage']
    df['rmq_rmc_feat']=df['Raw Material Quantity']*df['Raw Material Costs']
    df['oq_rmq_feat']=df['Order Quantity (pairs of shoes)']*df['Raw Material Quantity']
    df['oq_rmc_feat']=df['Order Quantity (pairs of shoes)']*df['Raw Material Costs']
    df['mean_feat']=df.loc[:, ini_feats].mean(axis=1)
    df['std_feat']=df.loc[:, ini_feats].std(axis=1)
    data=df.to_numpy()
    return data

x_train=features_extract_c(df_train)
x_test=features_extract_c(df_test)

"""
Validation dataset : 90%: train and 10%: validation
"""
X_train, X_val, Y_train, Y_val=train_test_split(x_train,y_train, 
                            test_size=0.1, random_state=42)

#%% Determination of learning Algorithms for Prediction of Vendors for orders
#Tried Support Vector and Decision Tree CLassifiers

#Normalization methods
normaliser= MinMaxScaler() # normalises data between 0 and 1
# normaliser=StandardScaler() # standardization(center around mean and unit variance)

# Tested statistical based methods
# model=SVC(gamma='auto', kernel='linear')
model=tree.DecisionTreeClassifier()
pipeline=make_pipeline(normaliser, model)
pipeline.fit(X_train, Y_train)

#%% Evaluation Metric based on Validation Set 
#y_pred=pipeline.predict(X_val[:1000,:])
y_pred=pipeline.predict(X_val)
score=accuracy_score(Y_val,y_pred)
print('size of validation set:', len(y_pred))
print('model accuracy:', score) #100%

#%% Prediction of Vendors for the x_test
y_test = pipeline.predict(x_test)
y_test=list(y_test.reshape(-1))
print('size of test set',len(y_test))
print('test distribution:', Counter(y_test))

#%% Excercise 3
#Returning the Vendor_enc and Vendor in df_test

"""
Task 3(a): Export the results in an Excel file:
The Finished Goods Orders spreadsheet with a new column “Vendor”
"""

df_test['Vendor_enc']=y_test
for ven,ven_enc in vendors:
    df_test.loc[df_test['Vendor_enc']==ven_enc, 'Vendor']=ven

#%% Returning the Vendor with NAN in df_fgo_with_bom
#This would be done using the index_new column
vendor_index=df_test.filter(['Vendor','index_new']).to_numpy()
for ven,indx in vendor_index:
    df_fgo_bom_rmp.loc[df_fgo_bom_rmp['index_new']==indx, 'Vendor']=ven

#Agregation of columns based on order Number
# Use lambda to safely handle mode (returns first mode if multiple)
ven_agr=df_fgo_bom_rmp.groupby(['Order Number'])['Vendor'].agg(lambda x: x.mode()[0] if len(x.mode()) > 0 else x.iloc[0]).to_frame()
rmq_agr=df_fgo_bom_rmp.groupby(['Order Number'])['Raw Material Quantity'].agg(pd.Series.mean).to_frame()
rmc_agr=df_fgo_bom_rmp.groupby(['Order Number'])['Raw Material Costs'].agg(pd.Series.mean).to_frame()

#%% Extracting df_fgo_new with Vendor Column
df_fgo_new=df_fgo
df_fgo_new['Vendor']=ven_agr['Vendor'].tolist()
print(df_fgo_new.head())

"""
Task 3(b): Export the results in an Excel file:
The Raw Material Positions spreadsheet with the netted Raw Material
Quantity and Raw Material Costs columns
"""
#Aggregated or neetted 'Raw Material Quantity' and 'Raw Material Costs' of the 852 finished good orders
df_rmp_fgo=pd.DataFrame({'Raw Material Quantity':rmq_agr['Raw Material Quantity'].tolist(),
                        'Raw Material Costs':rmc_agr['Raw Material Costs'].tolist()})

#%% Excel Sheet for tasks 3(a) and (3b)
# Create a Pandas Excel writer using 'openpyxl' as the engine.
writer = pd.ExcelWriter('Raw Material Netting Exercise-Output Data.xlsx', engine='openpyxl')
# Write each dataframe to a different worksheet
df_fgo_new.to_excel(writer, sheet_name='New Finished Goods Orders',index=False)
df_rmp_fgo.to_excel(writer, sheet_name='Raw Material Positions',index=False)
writer.save()
df_rmp_fgo.sample(10)
df_rmp_fgo.shape
#%%
#Task 4
#Output the total raw material liability of ABC Inc. in dollars after the netting
#total_raw_material_libility sum of all of the cost required to produced the finished good orders
total_raw_material_libility=df_rmp_fgo['Raw Material Costs'].sum()
print("${:.2f}".format(total_raw_material_libility))

#%% END OF THE CODE

#Comments
#df_fgo has primary key: Order Number
#df_bom has no primary and foreign keys
#df_rmp has no primary and foreign keys. However, relationships between
#the common attributes and other important attributes would be shown
    