import mysql.connector
from datetime import datetime, timezone
import os
from dotenv import load_dotenv

load_dotenv()
# ==========================================
# MYSQL CONFIGURATION
# ==========================================

DB_CONFIG = {
    "host": os.getenv("DB_HOST"),
    "port": int(os.getenv("DB_PORT", 3306)),
    "user": os.getenv("DB_USER"),
    "password": os.getenv("DB_PASSWORD"),
    "database": os.getenv("DB_NAME")
}

# ==========================================
# DATABASE CONNECTION
# ==========================================

def get_connection():
    return mysql.connector.connect(
        **DB_CONFIG
    )


# ==========================================
# INITIALIZE DATABASE
# ==========================================

def init_db():

    conn = get_connection()
    cursor = conn.cursor()

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS predictions (
            request_id VARCHAR(100) PRIMARY KEY,
            model_used VARCHAR(20) NOT NULL,
            model_name VARCHAR(100) NOT NULL,
            prediction INT NOT NULL,
            probability DOUBLE NOT NULL,
            actual INT NULL,
            correct INT NULL,
            timestamp DATETIME NOT NULL
        )
    """)

    conn.commit()

    cursor.close()
    conn.close()


# ==========================================
# LOG PREDICTION
# ==========================================

def log_prediction(
    request_id,
    model_used,
    model_name,
    prediction,
    probability
):

    conn = get_connection()
    cursor = conn.cursor()

    cursor.execute("""
        INSERT INTO predictions (
            request_id,
            model_used,
            model_name,
            prediction,
            probability,
            timestamp
        )
        VALUES (%s, %s, %s, %s, %s, %s)
    """, (
        request_id,
        model_used,
        model_name,
        int(prediction),
        float(probability),
        datetime.now(timezone.utc).replace(tzinfo=None)
    ))

    conn.commit()

    cursor.close()
    conn.close()


# ==========================================
# ADD FEEDBACK
# ==========================================

def add_feedback(
    request_id,
    actual
):

    conn = get_connection()
    cursor = conn.cursor()

    # Find prediction
    cursor.execute("""
        SELECT prediction
        FROM predictions
        WHERE request_id = %s
    """, (request_id,))

    row = cursor.fetchone()

    if row is None:

        cursor.close()
        conn.close()

        return False

    prediction = row[0]

    # Calculate correctness
    correct = int(
        int(prediction) == int(actual)
    )

    # Update feedback
    cursor.execute("""
        UPDATE predictions
        SET
            actual = %s,
            correct = %s
        WHERE request_id = %s
    """, (
        int(actual),
        correct,
        request_id
    ))

    conn.commit()

    cursor.close()
    conn.close()

    return True