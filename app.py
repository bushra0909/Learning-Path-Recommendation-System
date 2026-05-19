# -------------------------------
# Import libraries
# -------------------------------
import streamlit as st
import pandas as pd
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
# User-Course matrix
# -------------------------------
user_course_matrix = data.pivot_table(
    index="intern_id",
    columns="course_name",
    values="ratings"
).fillna(0)

# -------------------------------
# Cosine similarity (user similarity)
# -------------------------------
similarity = cosine_similarity(user_course_matrix)

similarity_df = pd.DataFrame(
    similarity,
    index=user_course_matrix.index,
    columns=user_course_matrix.index
)

# -------------------------------
# User input
# -------------------------------
intern_id = st.number_input("Enter Intern ID", min_value=1, step=1)

# -------------------------------
# Recommend button
# -------------------------------
if st.button("Recommend Courses"):

    if intern_id in similarity_df.index:

        # -------------------------------
        # Step 1: find similar users
        # -------------------------------
        similar_users = similarity_df[intern_id].sort_values(ascending=False)
        similar_users = similar_users.drop(intern_id)
        top_users = similar_users.head(5)

        # -------------------------------
        # Step 2: get user's already seen courses
        # -------------------------------
        user_courses = set(data[data["intern_id"] == intern_id]["course_name"])

        # -------------------------------
        # Step 3: collect courses from similar users
        # -------------------------------
        similar_users_courses = user_course_matrix.loc[top_users.index]

        # -------------------------------
        # Step 4: compute average score
        # -------------------------------
        course_scores = similar_users_courses.mean()

        # -------------------------------
        # Step 5: remove already completed courses
        # -------------------------------
        course_scores = course_scores[~course_scores.index.isin(user_courses)]

        # -------------------------------
        # Step 6: filter weak courses
        # -------------------------------
        course_scores = course_scores[course_scores >= 3]

        # sort recommendations
        course_scores = course_scores.sort_values(ascending=False)

        # -------------------------------
        # Step 7: show results with confidence
        # -------------------------------
        st.subheader("Recommended Courses")

        for course, score in course_scores.items():
            confidence = round(score * 20, 2)  # simple scaling for display
            st.write(f"{course}  |  Confidence: {confidence}%")

    else:
        st.error("Intern ID not found")