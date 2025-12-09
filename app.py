from flask import Flask, render_template, request
import joblib
import re
from nltk.corpus import stopwords
import nltk

nltk.download('stopwords')
stop_words = set(stopwords.words('english'))

app = Flask(__name__)


nb_model = joblib.load('models/naive_bayes_model.pkl')
lr_model = joblib.load('models/logistic_regression_model.pkl')
rf_model = joblib.load('models/random_forest_model.pkl')
vectorizer = joblib.load('models/tfidf_vectorizer.pkl')

def clean_text(text):
    text = re.sub(r'\W', ' ', text)
    text = text.lower()
    text = text.split()
    text = [word for word in text if word not in stop_words]
    return ' '.join(text)


@app.route("/")
def index():
    return render_template('index.html')



@app.route("/form")
def form():
    return render_template("form.html")


@app.route('/predict', methods=['POST'])
def predict():
    message = request.form['message']
    cleaned_message = clean_text(message)
    data = vectorizer.transform([cleaned_message])
    
    prediction_nb = nb_model.predict(data)
    result_nb = 'Spam' if prediction_nb[0] == 1 else 'Not Spam'

    prediction_lr = lr_model.predict(data)
    result_lr = 'Spam' if prediction_lr[0] == 1 else 'Not Spam'

    prediction_rf = rf_model.predict(data)
    result_rf = 'Spam' if prediction_rf[0] == 1 else 'Not Spam'

    result = {
        'Naive Bayes': result_nb,
        'Logistic Regression': result_lr,
        'Random Forest': result_rf
    }

    return render_template('result.html', result=result)


@app.route("/about")
def about():
    return render_template("about.html")


@app.route("/contact", methods=["GET", "POST"])
def contact():
    if request.method == "POST":
        return render_template("contact.html", submitted=True)

    return render_template("contact.html", submitted=False)



if __name__ == "__main__":
    app.run(debug=True)
