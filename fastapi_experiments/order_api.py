"""
FastAPI Order API — simple in-memory order management.
Run with: uvicorn order_api:app --reload
"""

from fastapi import FastAPI

app = FastAPI()
orders = []


@app.get("/")
def home():
    return {"message": "Order API — visit /docs for interactive API documentation"}


@app.post("/orders")
def create_order(item_id: int, price: float):
    if price < 0:
        return {"error": "Invalid price — must be positive"}

    order = {
        "order_id": len(orders) + 1,
        "item_id": item_id,
        "price": price,
    }
    orders.append(order)

    return {"message": "Order saved successfully", "order_id": order["order_id"]}


@app.get("/orders")
def get_orders():
    return {"total_orders": len(orders), "orders": orders}
