# ---------------------------------------------------
# IMPORT REQUIRED LIBRARIES
# ---------------------------------------------------

# pandas is used for reading and handling dataset files
import pandas as pd
# Convert data into matrix
from sklearn.metrics.pairwise import cosine_similarity
# ---------------------------------------------------
# LOAD DATASET
# ---------------------------------------------------

# Read the CSV file containing intern-course ratings
data=pd.read_csv("learning_data.csv")
# -------------------------------
# Create user-course matrix
# -------------------------------

# Rows = interns
# Columns = courses
# Values = ratings

user_course_matrix=data.pivot_table(
    index="intern_id",
    columns="course_name",
    values="rating").fillna(0)
# -------------------------------
# Calculate similarity between interns
# -------------------------------
similarity=cosine_similarity(user_course_matrix)
# -------------------------------
# Convert similarity into dataframe
# -------------------------------
similarity_df=pd.DataFrame(
    similarity,
    index=user_course_matrix.index,
    columns=user_course_matrix.index
)
# -------------------------------
# Show similarity matrix
# -------------------------------

print(similarity_df)