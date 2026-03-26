
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, mean_absolute_error, r2_score
from sklearn.cluster import KMeans
from mlxtend.frequent_patterns import apriori, association_rules

st.set_page_config(layout="wide")
st.title("🚀 LuxeLoop V10 FINAL (Fully Fixed & Complete)")

df = pd.read_csv("sample_training_data.csv")

section = st.sidebar.radio("Navigation",[
"Overview","EDA","Classification","Regression","Clustering","Association Rules","Recommendations"
])

# -------- Overview --------
if section=="Overview":
    col1,col2,col3 = st.columns(3)
    col1.metric("Users",len(df))
    col2.metric("Avg Spend",int(df.max_spend.mean()))
    col3.metric("Conversion %",round(df.luxe_loop_interest.mean()*100,2))

    st.subheader("Spend Distribution")
    st.plotly_chart(px.histogram(df,x="max_spend"))

# -------- EDA --------
if section=="EDA":
    st.plotly_chart(px.box(df,x="income_group",y="max_spend"))
    st.plotly_chart(px.scatter(df,x="trust_score",y="max_spend"))

    numeric = df.select_dtypes(include=["int64","float64"])
    st.plotly_chart(px.imshow(numeric.corr(), text_auto=True))

# encoding
df_enc = df.copy()
for col in df_enc.select_dtypes(include='object').columns:
    df_enc[col] = LabelEncoder().fit_transform(df_enc[col])

X = df_enc.drop("luxe_loop_interest",axis=1)
y = df_enc["luxe_loop_interest"]

X_train,X_test,y_train,y_test = train_test_split(X,y,test_size=0.2,random_state=42)

# -------- Classification --------
if section=="Classification":
    clf = RandomForestClassifier()
    clf.fit(X_train,y_train)
    pred = clf.predict(X_test)

    col1,col2 = st.columns(2)
    col1.metric("Accuracy",round(accuracy_score(y_test,pred),2))
    col1.metric("Precision",round(precision_score(y_test,pred),2))
    col2.metric("Recall",round(recall_score(y_test,pred),2))
    col2.metric("F1",round(f1_score(y_test,pred),2))

    st.write("Confusion Matrix")
    st.write(confusion_matrix(y_test,pred))

# -------- Regression --------
if section=="Regression":
    Xr = df_enc.drop("max_spend",axis=1)
    yr = df_enc["max_spend"]

    Xr_train,Xr_test,yr_train,yr_test = train_test_split(Xr,yr,test_size=0.2,random_state=42)

    reg = RandomForestRegressor()
    reg.fit(Xr_train,yr_train)

    preds = reg.predict(Xr_test)

    st.metric("MAE", int(mean_absolute_error(yr_test,preds)))
    st.metric("R2 Score", round(r2_score(yr_test,preds),2))

    plot_df = pd.DataFrame({"Actual": yr_test, "Predicted": preds})
    st.plotly_chart(px.scatter(plot_df,x="Actual",y="Predicted"))

# -------- Clustering --------
if section=="Clustering":
    scaler = StandardScaler()
    clusters = KMeans(n_clusters=4,random_state=42).fit_predict(scaler.fit_transform(X))
    df["cluster"]=clusters
    st.plotly_chart(px.scatter(df,x="max_spend",y="trust_score",color="cluster"))

# -------- Association --------
if section=="Association Rules":
    dummies = pd.get_dummies(df[["income_group","city_tier","purchase_frequency"]])
    freq = apriori(dummies,min_support=0.05,use_colnames=True)
    rules = association_rules(freq,metric="confidence",min_threshold=0.3)
    st.dataframe(rules)

# -------- Recommendations --------
if section=="Recommendations":
    st.success("Target high income + high trust users")
    st.info("Discounts for deal seekers")
    st.warning("Improve trust for new users")
