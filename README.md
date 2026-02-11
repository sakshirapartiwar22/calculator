# AI chatbot
from django.shortcuts import render
from django.http import HttpResponse
from django.views.decorators.csrf import csrf_exempt
from django.core.files.storage import FileSystemStorage
import os
import pymysql
import speech_recognition as sr
import subprocess
from sklearn.feature_extraction.text import TfidfVectorizer
from numpy import dot
from numpy.linalg import norm
from datetime import datetime

# Environment Variable for DB Password
DB_PASSWORD = os.environ.get("DB_PASSWORD")

# Global variables
questions = []
answers = []
vectorizer = None
tfidf = None
recognizer = sr.Recognizer()


# ================= DATABASE CONNECTION =================
def get_connection():
    return pymysql.connect(
        host='127.0.0.1',
        user='root',
        password=DB_PASSWORD,
        database='AIChatbot',
        charset='utf8'
    )


# ================= TRAIN MODEL =================
def trainModel():
    global questions, answers, vectorizer, tfidf

    questions = []
    answers = []

    con = get_connection()
    with con:
        cur = con.cursor()
        cur.execute("SELECT * FROM faq")
        rows = cur.fetchall()

        for row in rows:
            questions.append(row[0].strip().lower())
            answers.append(row[1])

    vectorizer = TfidfVectorizer(use_idf=True)
    tfidf = vectorizer.fit_transform(questions).toarray()


trainModel()


# ================= CHATBOT PAGE =================
def Chatbot(request):
    return render(request, 'Chatbot.html', {})


# ================= VOICE RECORD =================
@csrf_exempt
def record(request):
    global answers, vectorizer, tfidf, questions

    if request.method == "POST":
        audio_data = request.FILES.get('data')

        BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        static_path = os.path.join(BASE_DIR, 'ChatbotApp', 'static')

        if not os.path.exists(static_path):
            os.makedirs(static_path)

        record_path = os.path.join(static_path, 'record.wav')
        converted_path = os.path.join(static_path, 'record1.wav')

        # Save audio file
        fs = FileSystemStorage(location=static_path)
        fs.save('record.wav', audio_data)

        # Convert using ffmpeg (make sure ffmpeg is installed globally)
        subprocess.call(f'ffmpeg -i "{record_path}" "{converted_path}"', shell=True)

        with sr.AudioFile(converted_path) as source:
            audio = recognizer.record(source)

        try:
            text = recognizer.recognize_google(audio)
        except:
            return HttpResponse("Chatbot: Unable to recognize", content_type="text/plain")

        # Vector comparison
        query = text.strip().lower()
        test_vector = vectorizer.transform([query]).toarray()[0]

        max_score = 0
        best_index = -1

        for i in range(len(tfidf)):
            score = dot(tfidf[i], test_vector) / (norm(tfidf[i]) * norm(test_vector))
            if score > max_score:
                max_score = score
                best_index = i

        if best_index != -1:
            output = answers[best_index]
        else:
            output = "Sorry, I could not understand your question."

        return HttpResponse("Chatbot: " + output, content_type="text/plain")


# ================= ADD FAQ =================
def AddQuestion(request):
    return render(request, 'AddQuestion.html', {})


def AddQuestionAction(request):
    if request.method == 'POST':
        question = request.POST.get('t1')
        answer = request.POST.get('t2')

        con = get_connection()
        with con:
            cur = con.cursor()
            cur.execute(
                "INSERT INTO faq(question, answer) VALUES(%s, %s)",
                (question, answer)
            )
            con.commit()

        trainModel()  # retrain model

        return render(request, 'AddQuestion.html', {'data': 'FAQ added successfully'})
