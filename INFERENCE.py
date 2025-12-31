import numpy  as np
from tensorflow.keras.models import load_model
import nltk
import re
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences

# LOAD_MODEL:
# ========================================================================================
save_path = r"C:\Users\sivan\Desktop\DL_SAVED_MODELS\RNN_SAVED_MODEL(TWEET_SENTIMENT_ANALYSIS).h5"
model = load_model(save_path)

# USER_INPUT:
# =============================================================================================
user = input("ENTER_YOUR_TWEET_HERE\n")


user = user.lower()
user = re.sub("[^a-zA-Z0-9]","",user)
user =re.sub("^httpS+|^wwwS+","",user)

nltk.download('stopwords')
# REMOVE_STOP_WORDS:
# ===============================================================
user= user.split()
user = [words for word in user if word not in stopwords.words("english")]
user =" ".join(user)

# TOKENIZER:
# ============================================================
tokenizer = Tokenizer(num_words=50)
tokenized_sentence = tokenizer.texts_to_sequences([user])

# PADDING:
# -========================================================
max_len = 100
padding_sent = pad_sequences(tokenized_sentence, maxlen=max_len , padding="post")

# MODEL_PREDICT:
# =============================================================
out =model.predict(padding_sent)
print(out[0])

