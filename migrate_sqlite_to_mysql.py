import os
import sqlite3
import mysql.connector
from dotenv import load_dotenv

load_dotenv()

# ==============================
# SQLITE DATABASE
# ==============================

SQLITE_DB = "app/logs/predictions.db"


# ==============================
# MYSQL DATABASE
# ==============================

MYSQL_CONFIG = {
    "host": os.getenv("DB_HOST"),
    "port": int(os.getenv("DB_PORT", 3306)),
    "user": os.getenv("DB_USER"),
    "password": os.getenv("DB_PASSWORD"),
    "database": os.getenv("DB_NAME")
}

# ==============================
# CONNECT TO SQLITE
# ==============================

print("Connecting to SQLite...")

sqlite_conn = sqlite3.connect(SQLITE_DB)
sqlite_cursor = sqlite_conn.cursor()


# ==============================
# READ SQLITE DATA
# ==============================

rows = sqlite_cursor.execute("""
    SELECT
        request_id,
        model_used,
        model_name,
        prediction,
        probability,
        actual,
        correct,
        timestamp
    FROM predictions
""").fetchall()

print(f"SQLite records: {len(rows)}")


# ==============================
# CONNECT TO MYSQL
# ==============================

print("Connecting to MySQL...")

mysql_conn = mysql.connector.connect(
    **MYSQL_CONFIG
)

mysql_cursor = mysql_conn.cursor()

print("MySQL connection successful.")


# ==============================
# INSERT INTO MYSQL
# ==============================

insert_query = """
    INSERT IGNORE INTO predictions
    (
        request_id,
        model_used,
        model_name,
        prediction,
        probability,
        actual,
        correct,
        timestamp
    )
    VALUES (%s,%s,%s,%s,%s,%s,%s,%s)
"""


inserted = 0
skipped = 0


for row in rows:

    mysql_cursor.execute(
        insert_query,
        row
    )

    if mysql_cursor.rowcount == 1:
        inserted += 1
    else:
        skipped += 1


# ==============================
# SAVE CHANGES
# ==============================

mysql_conn.commit()


# ==============================
# VERIFY MYSQL
# ==============================

mysql_cursor.execute(
    "SELECT COUNT(*) FROM predictions"
)

mysql_count = mysql_cursor.fetchone()[0]


# ==============================
# RESULTS
# ==============================

print()
print("================================")
print("MIGRATION COMPLETE")
print("================================")

print(f"SQLite records : {len(rows)}")
print(f"Inserted       : {inserted}")
print(f"Skipped        : {skipped}")
print(f"MySQL records  : {mysql_count}")


# ==============================
# CLOSE CONNECTIONS
# ==============================

sqlite_cursor.close()
sqlite_conn.close()

mysql_cursor.close()
mysql_conn.close()


print()
print("Connections closed.")