import streamlit as st
import pandas as pd
import numpy as np
import os
import matplotlib.pyplot as plt
import requests
from datetime import datetime
import seaborn as sns

from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import mean_squared_error,root_mean_squared_error,r2_score

# logger

def log(message):
    timestamp=datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    print(f"[{timestamp}] {message}")

# Session State Initialization

if "cleaned_saved" not in st.session_state:
    st.session_state.cleaned_saved=False

if "df" not in st.session_state:
    st.session_state.df=None

if "df_clean" not in st.session_state:
    st.session_state.df_clean=None

# Folder Setup

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
RAW_DIR = os.path.join(BASE_DIR,"data","raw")
CLEAN_DIR = os.path.join(BASE_DIR,"data","cleaned")

os.makedirs(RAW_DIR,exist_ok=True)
os.makedirs(CLEAN_DIR,exist_ok=True)

log("Application Started")
log(f"RAW_DIR = {RAW_DIR}")
log(f"CLEAN_DIR = {CLEAN_DIR}")

# Page Config

st.set_page_config("Linear regression", layout = "wide")
st.title("Linear regression ")

# Step-1 : Data Ingestion

st.header("Step 1 : Data Ingestion")
log("Step 1 Started : Data Ingestion")

option = st.radio("Choose Data Source ", ["Download Dataset","Upload CSV"])

df = st.session_state.df
raw_path=None

if option == "Download Dataset":
    if st.button("Download Iris Dataset"):
        log("Downloading Iris Dataset")
        url = "https://raw.githubusercontent.com/mwaskom/seaborn-data/master/iris.csv"
        response = requests.get(url)

        raw_path=os.path.join(RAW_DIR,"iris.csv")
        with open(raw_path,"wb") as f:
            f.write(response.content)

        df = pd.read_csv(raw_path)
        st.session_state.df=df
        st.success("Dataset downloaded successfully")
        log(f"Iris Dataset saved at {raw_path}")

if option == "Upload CSV":
    uploaded_file = st.file_uploader("Upload CSV File", type = ["csv"])
    if uploaded_file:
        raw_path = os.path.join(RAW_DIR, uploaded_file.name)
        with open(raw_path,"wb") as f:
            f.write(uploaded_file.getbuffer())
        df = pd.read_csv(raw_path)
        st.session_state.df=df
        st.success("File uploaded successfully")
        log(f"Uploaded data saved at {raw_path}")

#-------------------------------------------------------------------------------------------#

# Step 2 : EDA

if df is not None:
    st.header("Step 2 : Exploratory Data Analysis")
    log("Step 2 started : EDA")

    st.dataframe(df.head())
    st.write("Shape:",df.shape)
    st.write("Missing Values:",df.isnull().sum())

    fig,ax = plt.subplots()
    sns.heatmap(df.select_dtypes(include='number').corr(),annot = True, cmap = "coolwarm", ax = ax)
    st.pyplot(fig)

    log("EDA Completed")

#--------------------------------------------------------------------------------------------#

# Step 3 : Data Cleaning

if df is not None:
    st.header("Step 3 : Data Cleaning")

    strategy = st.selectbox(
        "Missing value Strategy",
        ["Mean","Median","Drop Rows"]
    )

    df_clean = df.copy()

    if strategy == "Drop Rows":
        df_clean = df_clean.dropna()
    else:
        for col in df_clean.select_dtypes(include=np.number):
            if strategy == "Mean":
                df_clean[col] = df_clean[col].fillna(df_clean[col].mean())
            else:
                df_clean[col] = df_clean[col].fillna(df_clean[col].median())

    st.session_state.df_clean = df_clean
    st.success("Data Cleaning completed")
else:
    st.info("Please complete Step 1 (Data Ingestion) first...")

#---------------------------------------------------------------------------------------------#

# Step 4 : Save Cleaned Data

if st.button("Save Cleaned Dataset"):
    if st.session_state.df_clean is None:
        st.error("No Cleaned Data found. Please complete step 3 first...")
    else:
        timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        clean_filename = f"cleaned_dataset_{timestamp}.csv"
        clean_path = os.path.join(CLEAN_DIR, clean_filename)

        st.session_state.df_clean.to_csv(clean_path,index=False)

        st.success("Cleaned Dataset Saved")
        st.info(f"Saved at : {clean_path}")
        log(f"Cleaned dataset saved at {clean_path}")

#---------------------------------------------------------------------------------------------#

# Step 5 : Load Cleaned Dataset

st.header("Step 5 : Load Cleaned Dataset")

clean_files = os.listdir(CLEAN_DIR)

if not clean_files:
    st.warning("No cleaned datasets found. Please save atleast one dataset in Step 4...")
    log("No cleaned datasets available")
else:
    selected = st.selectbox("Select Cleaned Dataset", clean_files)
    df_model = pd.read_csv(os.path.join(CLEAN_DIR,selected))

    st.success(f"Loaded Dataset : {selected}")
    log(f"Loaded Cleaned Dataset : {selected}")

    st.dataframe(df_model.head())

#---------------------------------------------------------------------------------------------#
# Step 6 : Train Linear Regression

st.header("Step 6 : Train Linear Regression")
log("Step 6 started : Linear Regression Training")

target = st.selectbox("Select Target Column", df_model.columns)

y = df_model[target]

if y.dtype == "object":
    y = LabelEncoder().fit_transform(y)
    log("Target Column encoded")

# Select numeric features only

x = df_model.drop(columns=[target])
x = x.select_dtypes(include=np.number)

if x.empty:
    st.error("No numeric features available for training")
    st.stop()

# Scale Features

scaler = StandardScaler()
x = scaler.fit_transform(x)

# Train - test split

x_train, x_test, y_train, y_test = train_test_split(
    x, y, test_size=0.25, random_state=42
)

# Linear Regression

model = LinearRegression()
model.fit(x_train, y_train)

# Evaluation Metrics

y_pred = model.predict(x_test)

r2 = r2_score(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)

st.success(f"R² Score : {r2:.2f}")
st.info(f"MSE : {mse:.2f}")
st.info(f"RMSE : {rmse:.2f}")

log(f"Linear Regression trained successfully | R² Score = {r2:.2f}")

# Plot

fig, ax = plt.subplots()

ax.scatter(y_test, y_pred)
ax.set_xlabel("Actual Values")
ax.set_ylabel("Predicted Values")
ax.set_title("Actual vs Predicted")

st.pyplot(fig)