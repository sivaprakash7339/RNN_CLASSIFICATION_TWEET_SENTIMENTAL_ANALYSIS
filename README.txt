# RNN Tweet Emotion Classification

**Project Description:**  
This project performs tweet sentiment classification using a Bidirectional LSTM (RNN) model in Keras. The model predicts the sentiment of a tweet as a category (e.g., positive, negative, neutral).

**Dataset:**  
- Columns: `OriginalTweet`, `Sentiment`  
- Preprocessing includes text cleaning, stopwords removal, tokenization, and padding.  
- Random oversampling is used to handle class imbalance.

**Model Architecture:**  
- Embedding layer (input_dim=5000, output_dim=100)  
- Bidirectional LSTM (32 units)  
- Dropout layer (0.2)  
- Dense layers with relu and softmax activation  

**Training:**  
- Optimizer: Adam (learning_rate=0.0001)  
- Loss: Sparse Categorical Crossentropy  
- Batch size: 32, Epochs: 15  

**Saved Model:**  
- Trained model is saved as `.h5` file:  
