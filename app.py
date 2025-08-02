from flask import Flask, request, jsonify
import joblib
import numpy as np
from flask import Flask, render_template, request, redirect, url_for, session,send_from_directory
import os
from werkzeug.utils import secure_filename
from distutils.log import debug
from fileinput import filename
import smtplib 
from email.message import EmailMessage
from datetime import datetime
from werkzeug.utils import secure_filename
import sqlite3
import pickle
import sqlite3
import random

import numpy as np
import pandas as pd
from sklearn.metrics import precision_score
from sklearn.metrics import recall_score
from sklearn.metrics import f1_score
from sklearn.metrics import confusion_matrix
import seaborn as sns
import matplotlib.pyplot as plt   
import pandas as pd
import numpy as np
import pickle
from sklearn.metrics import accuracy_score

app = Flask(__name__)

model = joblib.load('optimized_thyroid_model.pkl')
scaler = joblib.load('scaler.pkl')  # Load the same scaler used in training

@app.route('/PredictAction', methods=['POST'])
def PredictAction():
    data = [float(x) for x in request.form.values()]
    print("Received input:", data, "Length:", len(data))

    features = np.array(data).reshape(1, -1)  # Convert to numpy array

    # Standardize input using the same scaler from training
    features = scaler.transform(features)

    # Get predictions & probabilities
    probabilities = model.predict_proba(features)[0]  # Get probability for all classes
    prediction = np.argmax(probabilities)  # Get class with the highest probability
    confidence = max(probabilities)  # Confidence score

    print("Predicted Class:", prediction, "Confidence:", confidence)

    # Define output messages
    output_mapping = {
        0: ("Negative", "No Treatment is needed."),
        1: ("Primary Hypothyroid", "Take daily Levothyroxine."),
        2: ("Secondary Hypothyroid", "Requires hormone replacement therapy.")
    }
    
    output, treat = output_mapping[prediction]

    # Format response
    response = {
        'prediction': int(prediction),
        'condition': output,
        'treatment': treat,
        'confidence': round(confidence, 4)
    }

    print("Response:", response)

    return render_template('result.html', msg=output, treat=treat, confidence=confidence)
    
@app.route('/')
def index():
    return render_template('index.html')
@app.route('/logon')
def logon():
	return render_template('register.html')

@app.route('/login')
def login():
	return render_template('login.html')
@app.route('/about')
def about():
	return render_template('about.html')
@app.route('/home')
def home():
	return render_template('home.html')

@app.route("/signup")
def signup():
    global otp, username, name, email, number, password
    username = request.args.get('user','')
    name = request.args.get('name','')
    email = request.args.get('email','')
    number = request.args.get('mobile','')
    password = request.args.get('password','')
    otp = random.randint(1000,5000)
    print(otp)
    msg = EmailMessage()
    msg.set_content("Your OTP is : "+str(otp))
    msg['Subject'] = 'OTP'
    msg['From'] = "mindsparkblore@gmail.com"
    msg['To'] = email
    
    
    s = smtplib.SMTP('smtp.gmail.com', 587)
    s.starttls()
    s.login("mindsparkblore@gmail.com", "djscowxdrtnlmock")
    s.send_message(msg)
    s.quit()
    return render_template("val.html")

@app.route('/predict_lo', methods=['POST'])
def predict_lo():
    global otp, username, name, email, number, password
    if request.method == 'POST':
        message = request.form['message']
        print(message)
        if int(message) == otp:
            print("TRUE")
            con = sqlite3.connect('signup.db')
            cur = con.cursor()
            cur.execute("insert into `info` (`user`,`email`, `password`,`mobile`,`name`) VALUES (?, ?, ?, ?, ?)",(username,email,password,number,name))
            con.commit()
            con.close()
            return render_template("login.html")
    return render_template("register.html")

@app.route("/signin")
def signin():

    mail1 = request.args.get('user','')
    password1 = request.args.get('password','')
    con = sqlite3.connect('signup.db')
    cur = con.cursor()
    cur.execute("select `user`, `password` from info where `user` = ? AND `password` = ?",(mail1,password1,))
    data = cur.fetchone()

    if data == None:
        return render_template("login.html")    

    elif mail1 == str(data[0]) and password1 == str(data[1]):
        return render_template("home.html")
    else:
        return render_template("login.html")

if __name__ == '__main__':
    app.run(debug=True)
