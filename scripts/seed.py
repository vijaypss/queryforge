"""
Seed sample data so the demo works immediately.

Creates SQLite databases for the `ecommerce` and `hr` schemas under data/db/, and
exposes ready-made document lists for the `content_platform` (MongoDB) schema.

Run:  python scripts/seed.py
"""
from __future__ import annotations

import os
import sqlite3
from pathlib import Path

DB_DIR = Path(os.getenv("QF_SQLITE_DIR", "data/db"))


def seed_ecommerce(path: Path) -> None:
    con = sqlite3.connect(path)
    cur = con.cursor()
    cur.executescript(
        """
        DROP TABLE IF EXISTS order_items; DROP TABLE IF EXISTS orders;
        DROP TABLE IF EXISTS products; DROP TABLE IF EXISTS categories;
        DROP TABLE IF EXISTS customers;
        CREATE TABLE customers (id INTEGER PRIMARY KEY, name TEXT, email TEXT, country TEXT, created_at DATE);
        CREATE TABLE categories (id INTEGER PRIMARY KEY, name TEXT);
        CREATE TABLE products (id INTEGER PRIMARY KEY, name TEXT, category_id INTEGER, price REAL, stock INTEGER);
        CREATE TABLE orders (id INTEGER PRIMARY KEY, customer_id INTEGER, status TEXT, total REAL, order_date DATE);
        CREATE TABLE order_items (id INTEGER PRIMARY KEY, order_id INTEGER, product_id INTEGER, quantity INTEGER, unit_price REAL);
        """
    )
    cur.executemany("INSERT INTO customers VALUES (?,?,?,?,?)", [
        (1, "Aarav Sharma", "aarav@example.com", "India", "2024-01-10"),
        (2, "Mia Johnson", "mia@example.com", "USA", "2024-02-15"),
        (3, "Liam Smith", "liam@example.com", "UK", "2024-03-20"),
        (4, "Priya Nair", "priya@example.com", "India", "2024-04-05"),
    ])
    cur.executemany("INSERT INTO categories VALUES (?,?)", [
        (1, "Electronics"), (2, "Apparel"), (3, "Home"),
    ])
    cur.executemany("INSERT INTO products VALUES (?,?,?,?,?)", [
        (1, "Wireless Headphones", 1, 199.0, 50),
        (2, "Smartphone", 1, 899.0, 20),
        (3, "T-Shirt", 2, 25.0, 200),
        (4, "Coffee Maker", 3, 75.0, 30),
        (5, "Laptop", 1, 1299.0, 10),
    ])
    cur.executemany("INSERT INTO orders VALUES (?,?,?,?,?)", [
        (1, 1, "shipped", 224.0, "2024-05-01"),
        (2, 2, "paid", 899.0, "2024-05-03"),
        (3, 1, "shipped", 1299.0, "2024-05-10"),
        (4, 4, "cancelled", 25.0, "2024-05-12"),
    ])
    cur.executemany("INSERT INTO order_items VALUES (?,?,?,?,?)", [
        (1, 1, 1, 1, 199.0), (2, 1, 3, 1, 25.0),
        (3, 2, 2, 1, 899.0), (4, 3, 5, 1, 1299.0), (5, 4, 3, 1, 25.0),
    ])
    con.commit()
    con.close()


def seed_hr(path: Path) -> None:
    con = sqlite3.connect(path)
    cur = con.cursor()
    cur.executescript(
        """
        DROP TABLE IF EXISTS reviews; DROP TABLE IF EXISTS employees; DROP TABLE IF EXISTS departments;
        CREATE TABLE departments (id INTEGER PRIMARY KEY, name TEXT, location TEXT);
        CREATE TABLE employees (id INTEGER PRIMARY KEY, name TEXT, department_id INTEGER, title TEXT, salary REAL, hire_date DATE, is_active INTEGER);
        CREATE TABLE reviews (id INTEGER PRIMARY KEY, employee_id INTEGER, year INTEGER, rating INTEGER);
        """
    )
    cur.executemany("INSERT INTO departments VALUES (?,?,?)", [
        (1, "Engineering", "Bengaluru"), (2, "Sales", "London"), (3, "HR", "Austin"),
    ])
    cur.executemany("INSERT INTO employees VALUES (?,?,?,?,?,?,?)", [
        (1, "Vijay Kumar", 1, "Senior Engineer", 95000, "2018-06-01", 1),
        (2, "Sara Lee", 1, "Engineer", 78000, "2021-03-15", 1),
        (3, "Tom Hardy", 2, "Sales Manager", 88000, "2019-09-10", 1),
        (4, "Nina Patel", 3, "HR Analyst", 62000, "2022-01-20", 0),
        (5, "Omar Said", 2, "Account Exec", 71000, "2023-07-01", 1),
    ])
    cur.executemany("INSERT INTO reviews VALUES (?,?,?,?)", [
        (1, 1, 2024, 5), (2, 2, 2024, 4), (3, 3, 2024, 3),
        (4, 4, 2024, 2), (5, 5, 2024, 5),
    ])
    con.commit()
    con.close()


def content_platform_documents() -> dict[str, list[dict]]:
    """Documents for the MongoDB demo (loaded by the engine/executor at runtime)."""
    return {
        "authors": [
            {"name": "Aarav Sharma", "country": "India", "followers": 1200},
            {"name": "Mia Johnson", "country": "USA", "followers": 8400},
            {"name": "Lukas Weber", "country": "Germany", "followers": 530},
        ],
        "posts": [
            {"title": "Intro to RAG", "author": "Aarav Sharma", "status": "published",
             "tags": ["ai", "rag"], "views": 5400, "comments": 32},
            {"title": "MLOps 101", "author": "Aarav Sharma", "status": "published",
             "tags": ["mlops", "devops"], "views": 3100, "comments": 12},
            {"title": "Draft: Agents", "author": "Mia Johnson", "status": "draft",
             "tags": ["ai", "agents"], "views": 0, "comments": 0},
            {"title": "Vector DBs explained", "author": "Mia Johnson", "status": "published",
             "tags": ["ai", "databases"], "views": 9800, "comments": 71},
            {"title": "Python tips", "author": "Lukas Weber", "status": "archived",
             "tags": ["python"], "views": 2200, "comments": 8},
        ],
    }


def main() -> None:
    DB_DIR.mkdir(parents=True, exist_ok=True)
    seed_ecommerce(DB_DIR / "ecommerce.db")
    seed_hr(DB_DIR / "hr.db")
    print(f"Seeded SQLite databases in {DB_DIR}/ (ecommerce.db, hr.db)")
    print("MongoDB demo data is provided in-process by content_platform_documents().")


if __name__ == "__main__":
    main()
