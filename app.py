import streamlit as st
import pandas as pd
from sklearn import datasets
import matplotlib.pyplot as plt

# Load the Iris dataset from scikit-learn
@st.cache_data

def load_iris_data():
    iris = datasets.load_iris()
    # convert to pandas DataFrame for easier manipulation
    df = pd.DataFrame(iris.data, columns=iris.feature_names)
    df["target"] = iris.target
    return df


def main():
    st.title("Iris Dataset Explorer")

    # Load data
    data = load_iris_data()

    # Display first few rows
    st.subheader("First rows of the dataset")
    st.dataframe(data.head())

    # Show summary statistics
    st.subheader("Summary statistics")
    st.write(data.describe())

    # Column selection for plotting
    st.subheader("Plots")
    numeric_cols = data.select_dtypes(include=["number"]).columns.tolist()

    # allow the user to select columns
    x_col = st.selectbox("Select X column", numeric_cols)
    y_col = st.selectbox("Select Y column (for scatter)", numeric_cols, index=1)

    # histogram of selected column
    st.write(f"Histogram for {x_col}")
    fig_hist, ax_hist = plt.subplots()
    ax_hist.hist(data[x_col], bins=20, color="skyblue", edgecolor="black")
    ax_hist.set_xlabel(x_col)
    ax_hist.set_ylabel("Frequency")
    st.pyplot(fig_hist)

    # scatter plot
    st.write(f"Scatter plot: {x_col} vs {y_col}")
    fig_scatter, ax_scatter = plt.subplots()
    ax_scatter.scatter(data[x_col], data[y_col], c=data["target"], cmap="viridis")
    ax_scatter.set_xlabel(x_col)
    ax_scatter.set_ylabel(y_col)
    st.pyplot(fig_scatter)


if __name__ == "__main__":
    main()
