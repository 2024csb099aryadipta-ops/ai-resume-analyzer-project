from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

print("AI Resume Analyzer")
print("-------------------")

resume = input("Paste your resume text:\n")
job = input("\nPaste job description:\n")

documents = [resume, job]

vectorizer = TfidfVectorizer(stop_words='english')
tfidf = vectorizer.fit_transform(documents)

similarity = cosine_similarity(tfidf[0:1], tfidf[1:2])[0][0]

score = round(similarity * 100, 2)

print("\nATS Match Score:", score, "%")

if score < 50:
    print("Low match. Consider adding relevant skills.")
elif score < 75:
    print("Moderate match. Resume can be improved.")
else:
    print("Strong match with the job description.")