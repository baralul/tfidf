import os
import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Mount Docs
folder_path = r'D:\akbar\Documents\Uni\TKI\UAS\docs'

def load_documents(path):
    documents = []
    filenames = []
    # Mengambil semua file .txt di folder
    for filename in os.listdir(path):
        if filename.endswith(".txt"):
            with open(os.path.join(path, filename), 'r', encoding='utf-8') as file:
                documents.append(file.read())
                filenames.append(filename)
    return documents, filenames


# Load data
raw_documents, filenames = load_documents(folder_path)

# Implementasi TF-IDF
# Menghitung TF, IDF, dan TF-IDF secara otomatis
vectorizer = TfidfVectorizer(stop_words='english') # stop_words membuang kata-kata yang tidak memiliki makna informatif seperti "the", "is", "at", atau "which".
tfidf_matrix = vectorizer.fit_transform(raw_documents)

# Fungsi Pencarian dan Skoring
def search_system(query, k=5):
    # Transformasi query ke vektor
    query_vec = vectorizer.transform([query])

    # Hitung Cosine Similarity
    scores = cosine_similarity(query_vec, tfidf_matrix).flatten()

    # Urutkan index berdasarkan skor tertinggi
    results_idx = scores.argsort()[::-1]

    print(f"Hasil Pencarian untuk: '{query}'\n")
    for i in range(k):
        idx = results_idx[i]
        if scores[idx] > 0:
            print(f"Rank {i+1} [{filenames[idx]}] - Score: {scores[idx]:.4f}")
            # Menampilkan 200 karakter pertama dokumen sebagai preview
            print(f"Snippet: {raw_documents[idx][:200]}...\n")

if raw_documents:
    print("Ketik 'q' untuk menghentikan program.\n")

    while True:
        # Mengambil input dari user secara terus-menerus
        user_query = input("Masukkan query pencarian: ")

        # Cek kondisi untuk berhenti
        if user_query.lower() in ['q']:
            print("Program dihentikan. Sampai jumpa!")
            break

        # Jalankan fungsi pencarian
        if user_query.strip() == "":
            print("Query tidak boleh kosong, silakan coba lagi.")
            continue

        print("\n" + "="*50)
        search_system(user_query, k=3) # Menampilkan top 3 dokumen paling relevan
        print("="*50 + "\n")
else:
    print("Folder kosong atau path salah. Pastikan file .txt sudah ada di Drive.")