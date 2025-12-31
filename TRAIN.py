
import pandas as pd
import numpy as np
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense , Dropout,Embedding,Bidirectional,LSTM
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from tensorflow.keras.optimizers import Adam
from imblearn.over_sampling import RandomOverSampler
import re
import nltk
from nltk.corpus import stopwords
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.preprocessing.text import Tokenizer


data  = pd .read_csv(r"C:\Users\sivan\Desktop\ML_DATASET\DL_DATASET\RNN_CLASSIFICATION\TWEET_SENTIMENT_ANALYSIS.csv",encoding="ISO-8859-1")
# print(data.head())
# print("DESCRIB\n",data.describe())
# print("info\n",data.info)
# print("null_values\n",data.isnull().sum())
# print("columns\n",data.columns)

x = data["OriginalTweet"]
y = data["Sentiment"]

nltk.download('stopwords')


# NLP:
# ====================================================================
def clean_text(text):
    text = text.lower()
    text = re.sub(r"[^a-zA-Z0-9]", " ", text)
    text = re.sub("https\S+|www\S+", "", text)
    text = text.split()
    text =[word for word in text if word not in stopwords.words("english")]
    return " ".join(text)
cleaned_text=[clean_text(text) for text in x]

# LABEL_ENCODING:
# =========================================================================
le = LabelEncoder()
data["Sentiment"] = le.fit_transform(data["Sentiment"])

y = data["Sentiment"]


# TOKENIZATION:
# ========================================================================

tokenizer = Tokenizer(num_words=5000)
tokenizer.fit_on_texts(cleaned_text)
tokenized_sentence = tokenizer.texts_to_sequences(cleaned_text)

# PADDDING:
# ==========================================================================
max_len = 100
padding_sent = pad_sequences(tokenized_sentence, maxlen=max_len , padding="post")

# HANDLE_IMABALNCE:
# ==================================================================
ros = RandomOverSampler(random_state=42)
X_resampled, y_resampled = ros.fit_resample(padding_sent, y)

# MODEL:
model = Sequential()
model.add(Embedding(input_dim=5000, output_dim=100,input_length=max_len))
model.add(Bidirectional(LSTM(32,return_sequences=False)))
model.add(Dropout(0.2))
model.add(Dense(64,activation='relu'))
model.add(Dense(len(np.unique(y)),activation="softmax"))

model.compile(optimizer =Adam(learning_rate = 0.0001),loss="sparse_categorical_crossentropy",metrics=["accuracy"])

# TRAIN_TEST_SPLIT :
# ===============================================
x_train,x_test,y_train,y_test = train_test_split(X_resampled,y_resampled,test_size=0.2,random_state=42)

# TRAIN_MODEL:
# =======================================================
MODEL = model.fit(x_train,y_train,validation_data=(x_test,y_test),batch_size=32,epochs=15)

# SAVE_MODEL:
# ========================================================
model.save(r"C:\Users\sivan\Desktop\DL_SAVED_MODELS\RNN_SAVED_MODEL(TWEET_SENTIMENT_ANALYSIS).h5")

print("MODEL_HAS_SAVED")