import pandas as pd
import numpy as np
import seaborn as sns
import joblib
import neattext.functions as nfx # This should now work after installing the library.
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression


df = pd.read_csv("emotion_dataset.csv")
df.head()

df['Emotion'].value_counts()

sns.countplot(x='Emotion',data=df)


# Remove the user handles
df['Clean_Text'] = df['Text'].apply(nfx.remove_userhandles)

dir(nfx)


# Remove the stopwords
df['Clean_Text'] = df['Clean_Text'].apply(nfx.remove_stopwords)

df 

x = df['Clean_Text']
y = df['Emotion']



x_train,x_test,y_train,y_test = train_test_split(x,y,test_size=0.2,random_state=42)


pipe_lr = Pipeline(steps=[('tfidf', TfidfVectorizer()), 
                          ('lr', LogisticRegression(max_iter=1000))])
pipe_lr.fit(x_train, y_train)
print("Logistic Regression Score:", pipe_lr.score(x_test, y_test))


pipe_svm = Pipeline(steps=[('cv',CountVectorizer()),('svc', SVC(kernel = 'rbf', C = 10, probability=True))]) # Set probability=True
pipe_svm.fit(x_train,y_train)
pipe_svm.score(x_test,y_test)
# print("Svm Score:", pipe_svm.score(x_test, y_test))

pipe_rf = Pipeline(steps=[('cv',CountVectorizer()),('rf', RandomForestClassifier(n_estimators=10))])
pipe_rf.fit(x_train,y_train)
pipe_rf.score(x_test,y_test)
# print("R f Score:", pipe_rf.score(x_test, y_test))

# Save the model in the pickel file
pipeline_file = open("text_emotion.pkl","wb")
joblib.dump(pipe_svm,pipeline_file)
pipeline_file.close()



