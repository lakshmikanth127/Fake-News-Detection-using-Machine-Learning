from flask import Flask, render_template, request
from model.predict import predict_label
from database.db import init_db, log_prediction

app = Flask(__name__)
init_db()

@app.route('/', methods=['GET', 'POST'])
def home():
    prediction = None
    if request.method == 'POST':
        news_text = request.form['news']
        prediction = predict_label(news_text)
        log_prediction(news_text, prediction)
    return render_template('index.html', prediction=prediction)

if __name__ == '__main__':
    app.run(debug=True)
