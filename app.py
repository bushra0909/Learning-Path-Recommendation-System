# -------------------------------
# Import libraries
# -------------------------------

import streamlit as st
import pandas as pd

# Compare similarity between users
from sklearn.metrics.pairwise import cosine_similarity


# -------------------------------
# App title
# -------------------------------

st.title("Learning Path Recommendation System")


# -------------------------------
# Load dataset
# -------------------------------

data = pd.read_csv("learning_data.csv")


# -------------------------------
# Create user-course matrix
# -------------------------------

user_course_matrix = data.pivot_table(
    index='intern_id',
    columns='course_name',
    values='rating'
).fillna(0)


# -------------------------------
# Calculate similarity
# -------------------------------

similarity = cosine_similarity(user_course_matrix)


# Convert similarity matrix into dataframe
similarity_df = pd.DataFrame(
    similarity,
    index=user_course_matrix.index,
    columns=user_course_matrix.index
)


# -------------------------------
# User input
# -------------------------------

intern_id = st.number_input(
    "Enter Intern ID",
    min_value=1,
    step=1
)


# -------------------------------
# Recommendation button
# -------------------------------

if st.button("Recommend Courses"):

    # Check if intern exists
    if intern_id in similarity_df.index:

        # Get similar users
        similar_users = similarity_df[intern_id].sort_values(
            ascending=False
        )

        # Remove same user
        similar_users = similar_users.drop(intern_id)

        # Get most similar user
        most_similar_user = similar_users.index[0]

        # Get courses of similar user
        recommended_courses = user_course_matrix.loc[
            most_similar_user
        ]

        # Keep only highly rated courses
        recommended_courses = recommended_courses[
            recommended_courses >= 4
        ]

        # -------------------------------
        # Show results
        # -------------------------------

        st.subheader("Recommended Courses")

        for course in recommended_courses.index:
            st.write(course)

    else:
        st.error("Intern ID not found")