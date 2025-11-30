#content based reccomendation 
import pandas as pd

movies_data = pd.read_csv("lesson 11/movies_metadata.csv")
movies_data = movies_data.head()
print(movies_data.head())

#purpose of TfidFVectorizer
#Term Freequency Inverse Document Frequency 
#converts text datas into numerical matrix data 
from sklearn.feature_extraction.text import TfidfVectorizer

tfidf = TfidfVectorizer(stop_words = "english") # stop words are like: a, an, its, it, the etc
movies_data["overview"] = movies_data["overview"].fillna(" ")
tfidf_matrix = tfidf.fit_transform(movies_data["overview"])

print(tfidf_matrix.shape)

#getting the intrests of the users 
print(tfidf.get_feature_names_out()[5000:5010])

from sklearn.metrics.pairwise import linear_kernel
cosine_similarity = linear_kernel(tfidf_matrix, tfidf_matrix)

indices = pd.Series(movies_data.index, index = movies_data["title"]).drop_duplicates()

def get_reccomendation(title, cosine_sim= cosine_similarity):
    if title not in indices:
        return f"X Movie '{title}' not found. Try another one"
    idx = indices[title]
    sim_scores = list(enumerate(cosine_sim[idx]))
    sim_scores = sorted(sim_scores,key = lambda x:x[1], reverse = True)
    sim_scores = sim_scores[1:11]
    movie_indices = [i[0] for i in sim_scores]
    return movies_data["title"].iloc[movie_indices]

print(movies_data["title"].dropna().sort_values().unique())
print(get_reccomendation("The Dark Night Rises"))



