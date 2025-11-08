# Importing libraries
import tensorflow as tf
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.layers import Dense, Input, GlobalMaxPooling1D
from tensorflow.keras.layers import LSTM, Embedding
from tensorflow.keras.models import Model

# Importing dataset
df = pd.read_csv('spam.csv', encoding='ISO-8859-1')

# dropping unnecessary columns
df = df.drop(["Unnamed: 2", "Unnamed: 3", "Unnamed: 4"], axis=1)

# renaming columns
df.columns = ['labels', 'data']

# creating binary labels (0 and 1)
df['b_labels'] = df['labels'].map({'ham': 0, 'spam': 1}) # creating new column as 'b_labels'
y = df['b_labels'].values

# Splitting dataset to training set and test set
x_train, x_test, y_train, y_test = train_test_split(df['data'], y, test_size=0.33)

# Converting sentences to sequences
max_vocab_size = 20000
tokenizer = Tokenizer(num_words=max_vocab_size)
tokenizer.fit_on_texts(x_train)
sequences_train = tokenizer.texts_to_sequences(x_train)
sequences_test = tokenizer.texts_to_sequences(x_test)

word2idx = tokenizer.word_index
V = len(word2idx)

# Padding training and test sets
data_train = pad_sequences(sequences_train)

# setting the value of T to get sequence length
T = data_train.shape[1]

# padding the test set
data_test = pad_sequences(sequences_test, maxlen=T)

# Creating the model

# Choosing embedding dimensionality
D = 20  # this is a hyperparameter, we can choose any word vector size that we want

# Hidden state vector size (dimensionality)
M = 15

# Input layer
i = Input(shape=(T,))  # input layer takes in sequences of integers, so shape is T

# Embedding layer
x = Embedding(V + 1, D)(i) # This takes in sequences of integers and returns sequences of word vectors
# This will be an N * T * D array
# we want size of embedding to (V + 1) x D, because first word index starts from 1 and not 0

# LSTM layer
x = LSTM(M, return_sequences=True)(x)
x = GlobalMaxPooling1D()(x)

# Dense layer
x = Dense(1, activation='sigmoid')(x)
# it is a binary classification problem, so we are using activation function ='sigmoid'

model = Model(i, x)

# Compiling the model
model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])

# Training the model
r = model.fit(x=data_train, y=y_train, epochs=10, validation_data=(data_test, y_test))

# Representing loss per iteration
plt.plot(r.history['loss'], label='Loss')
plt.plot(r.history['val_loss'], label='Validation Loss')
plt.legend()
plt.show()

# Representing accuracy per iteration
plt.plot(r.history['accuracy'], label='Accuracy')
plt.plot(r.history['val_accuracy'], label='Validation accuracy')
plt.legend()
plt.show()