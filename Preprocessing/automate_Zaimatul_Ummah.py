# -*- coding: utf-8 -*-

#Nama : Zaimatul Ummah

#ID : M013D5X2007

#Link Kaggle : https://www.kaggle.com/datasets/andrewmvd/cyberbullying-classification

#Import Library

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf

#3. Memuat Dataset

#!pip install gdown

import gdown

url_dataset = 'https://drive.google.com/file/d/1lLHKuydJ1GH5bmbgbUcafGt2d9TKxXj2/view?usp=sharing'

# buat direct link
file_id = '1lLHKuydJ1GH5bmbgbUcafGt2d9TKxXj2'
url = f'https://drive.google.com/uc?id={file_id}'
output = 'cyberbullying_tweets.csv'

# download file
gdown.download(url, output, quiet=False)

# load CSV
df = pd.read_csv(output)

# cek data
df.head(10)

df['cyberbullying_type'].value_counts()

df = df[~df['cyberbullying_type'].isin(['not_cyberbullying', 'other_cyberbullying'])]
df['cyberbullying_type'].value_counts()

df.head()

df.info()

df.isna().sum()

df.duplicated().sum()

df = df.drop_duplicates()
df.duplicated().sum()

#4. Exploratory Data Analysis (EDA)

df['cyberbullying_type'].value_counts()

df['cyberbullying_type'].value_counts().plot(kind='bar', figsize=(10, 5), color='skyblue')
plt.title('Histogram of Cyberbullying Types')
plt.xlabel('Cyberbullying Type')
plt.ylabel('Frequency')
plt.show()

from wordcloud import WordCloud

cyberbullying_types = df['cyberbullying_type'].unique()

for ctype in cyberbullying_types:
    subset = df[df['cyberbullying_type'] == ctype]
    text = ' '.join(subset['tweet_text'].values)
    wordcloud = WordCloud(width=800, height=400, background_color='white').generate(text)

    plt.figure(figsize=(10, 5))
    plt.imshow(wordcloud, interpolation='bilinear')
    plt.title(f'Word Cloud for {ctype}')
    plt.axis('off')
    plt.show()

 #5. Data Preprocessing**

df['cyberbullying_type'].value_counts()

import pandas as pd
import string
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize

# Download resource NLTK
nltk.download('punkt')
nltk.download('punkt_tab')
nltk.download('wordnet')
nltk.download('omw-1.4')
nltk.download('stopwords')

# Inisialisasi
lemmatizer = WordNetLemmatizer()
stop_words = set(stopwords.words('english'))

# Pastikan semua data string
df['tweet_text'] = df['tweet_text'].astype(str)

# Preprocessing function
def preprocess_text(text):
    # lowercase
    text = text.lower()

    # hapus punctuation
    text = text.translate(str.maketrans('', '', string.punctuation))

    # hapus angka
    text = pd.Series(text).replace(r'\d+', '', regex=True).iloc[0]

    # hapus url
    text = pd.Series(text).replace(r'http\S+|www\S+|https\S+', '', regex=True).iloc[0]

    # hapus mentions
    text = pd.Series(text).replace(r'@\w+', '', regex=True).iloc[0]

    # hapus hashtag simbol #
    text = text.replace('#', '')

    # tokenisasi
    tokens = word_tokenize(text)

    # hapus stopwords & lemmatize
    tokens = [lemmatizer.lemmatize(word, pos='v') for word in tokens if word not in stop_words]

    return tokens

# Terapkan ke dataset
df['clean_text'] = df['tweet_text'].apply(preprocess_text)

# cek hasil
df.head()

category = pd.get_dummies(df['cyberbullying_type'])
df_baru = pd.concat([df, category], axis=1)
df_baru = df_baru.drop(columns='cyberbullying_type')

df_baru.columns

# mengubah nilai-nilai dari dataframe ke dalam tipe data numpy array

tweets = df['clean_text'].astype(str)
labels = pd.get_dummies(df['cyberbullying_type']).values

#type = df_baru[[
#    'age', 'ethnicity', 'gender', 'religion']].values

from sklearn.model_selection import train_test_split

tweets_latih, tweets_test, labels_latih, labels_test = train_test_split(
    tweets, labels, test_size=0.2, random_state=42
)

#tweet_latih, tweet_test, type_latih, type_test = train_test_split(tweet, type, test_size=0.2)

# tokenisasi

from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences


tokenizer = Tokenizer(num_words=5000, oov_token='*')
tokenizer.fit_on_texts(tweets_latih)

seq_latih = tokenizer.texts_to_sequences(tweets_latih)
seq_test = tokenizer.texts_to_sequences(tweets_test)

padded_latih = pad_sequences(seq_latih)
padded_test = pad_sequences(seq_test)

# Simpan semua data siap model ke file npy supaya bisa di-load di file lain
import numpy as np
np.save('padded_latih.npy', padded_latih)
np.save('padded_test.npy', padded_test)
np.save('labels_latih.npy', labels_latih)
np.save('labels_test.npy', labels_test)

!ls -lh *.npy

padded_latih = np.load('padded_latih.npy', allow_pickle=True)
padded_test = np.load('padded_test.npy', allow_pickle=True)
labels_latih = np.load('labels_latih.npy', allow_pickle=True)
labels_test = np.load('labels_test.npy', allow_pickle=True)

print(padded_latih.shape, labels_latih.shape)
print(padded_test.shape, labels_test.shape)