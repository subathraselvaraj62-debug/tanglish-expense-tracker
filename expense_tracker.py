import re
from pathlib import Path

import pandas as pd
import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB

st.title("Tanglish Expense Tracker")


@st.cache_resource
def train_model():
    # Read the training data from expenses.csv (same folder as this file)
    data = pd.read_csv(Path(__file__).parent / "expenses.csv")

    # Character-based features, so spelling variations
    # like biriyani / briyani / biryani still look similar
    vectorizer = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4))
    X = vectorizer.fit_transform(data["text"].str.lower())

    model = MultinomialNB()
    model.fit(X, data["category"])
    return vectorizer, model


vectorizer, model = train_model()

# Keep the list of expenses while the app is open
if "expenses" not in st.session_state:
    st.session_state.expenses = []

# The box clears after every Add, and pressing Enter also adds
with st.form("expense_form", clear_on_submit=True):
    entry = st.text_input("Type your expense (example: biriyani 250)")
    submitted = st.form_submit_button("Add")

if submitted:
    match = re.search(r"(\d+)\s*$", entry.strip())
    if not match:
        st.warning("Please type the amount at the end, like: bus 30")
    else:
        amount = int(match.group(1))
        description = entry.strip()[: match.start()].strip()
        if not description:
            st.warning("Please type what you spent on, like: bus 30")
        else:
            category = model.predict(vectorizer.transform([description.lower()]))[0]
            st.session_state.expenses.append(
                {"Item": description, "Amount": amount, "Category": category}
            )
            st.success(f"Added: {description} (Rs {amount}) -> {category}")

if st.session_state.expenses:
    df = pd.DataFrame(st.session_state.expenses)

    st.subheader("Your expenses")
    st.dataframe(df)

    st.metric("Total spent", f"Rs {df['Amount'].sum()}")

    st.subheader("Spending by category")
    st.bar_chart(df.groupby("Category")["Amount"].sum())