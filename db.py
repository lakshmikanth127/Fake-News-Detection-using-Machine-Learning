import sqlite3

def init_db():
    conn = sqlite3.connect('backend/database/predictions.db')
    c = conn.cursor()
    c.execute('''CREATE TABLE IF NOT EXISTS logs (id INTEGER PRIMARY KEY, text TEXT, prediction INTEGER)''')
    conn.commit()
    conn.close()

def log_prediction(text, prediction):
    conn = sqlite3.connect('backend/database/predictions.db')
    c = conn.cursor()
    c.execute('INSERT INTO logs (text, prediction) VALUES (?, ?)', (text, prediction))
    conn.commit()
    conn.close()
