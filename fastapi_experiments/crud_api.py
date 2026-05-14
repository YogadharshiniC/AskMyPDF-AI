"""
FastAPI CRUD API for a To-Do list using SQL Server.
Run with: uvicorn crud_api:app --reload
"""

import os
from fastapi import FastAPI
import pyodbc

app = FastAPI()

# Database connection — replace placeholders with your actual credentials
# Tip: Use environment variables or a .env file for real projects
conn = pyodbc.connect(
    f"DRIVER={{ODBC Driver 18 for SQL Server}};"
    f"SERVER={os.getenv('DB_SERVER', 'YOUR_SERVER_IP')};"
    f"DATABASE={os.getenv('DB_NAME', 'YOUR_DATABASE')};"
    f"UID={os.getenv('DB_USER', 'YOUR_USERNAME')};"
    f"PWD={os.getenv('DB_PASSWORD', 'YOUR_PASSWORD')};"
    f"TrustServerCertificate=yes;"
)


@app.get("/")
def get_home():
    return {"message": "To-Do List API — visit /docs for interactive API documentation"}


@app.post("/tasks")
def add_task(taskname: str):
    cursor = conn.cursor()
    cursor.execute("INSERT INTO python_tasks(task_name) VALUES (?)", taskname)
    conn.commit()
    return {"message": "Task added successfully"}


@app.get("/tasks")
def get_tasks():
    cursor = conn.cursor()
    cursor.execute("SELECT * FROM python_tasks")

    tasks = []
    for row in cursor:
        tasks.append({"id": row[0], "task_name": row[1]})

    return {"status": "success", "total_tasks": len(tasks), "tasks": tasks}


@app.delete("/tasks/{task_id}")
def delete_task(task_id: int):
    cursor = conn.cursor()
    cursor.execute("DELETE FROM python_tasks WHERE id = ?", task_id)
    conn.commit()
    return {"message": "Task deleted successfully"}


@app.put("/tasks/{task_id}")
def update_task(task_id: int, task_name: str):
    cursor = conn.cursor()
    cursor.execute("UPDATE python_tasks SET task_name = ? WHERE id = ?", (task_name, task_id))
    conn.commit()
    return {"message": f"Task {task_id} updated successfully"}
