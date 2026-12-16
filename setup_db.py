import duckdb

DB_FILE = "sales.duckdb"


def create_database(db_path: str = DB_FILE) -> None:
    conn = duckdb.connect(db_path)
    try:
        # Drop child table first so the script can be re-run cleanly
        conn.execute("DROP TABLE IF EXISTS orders;")
        conn.execute("DROP TABLE IF EXISTS customers;")

        # 1. Create customers (dimension table)
        conn.execute("""
            CREATE TABLE customers (
                customer_id   INTEGER PRIMARY KEY,
                customer_name VARCHAR NOT NULL,
                region        VARCHAR NOT NULL
            );
        """)

        # 2. Create orders (fact table)
        conn.execute("""
            CREATE TABLE orders (
                order_id     INTEGER PRIMARY KEY,
                customer_id  INTEGER NOT NULL REFERENCES customers(customer_id),
                product      VARCHAR NOT NULL,
                amount       DOUBLE NOT NULL,
                discount_pct DOUBLE NOT NULL,
                status       VARCHAR NOT NULL
            );
        """)

        # 3. Insert sample customers
        customers_data = [
            (1, "Alice", "Europe"),
            (2, "Bob", "North America"),
            (3, "Charlie", "Asia"),
            (4, "Diana", "Europe"),
            (5, "Evan", "North America"),
        ]
        conn.executemany(
            "INSERT INTO customers VALUES (?, ?, ?);",
            customers_data,
        )

        # 4. Insert sample orders (completed, pending, refunded with varying discounts)
        orders_data = [
            (101, 1, "Laptop",   1200.0, 10.0, "completed"),
            (102, 1, "Mouse",      50.0,  0.0, "completed"),
            (103, 2, "Monitor",   400.0,  5.0, "completed"),
            (104, 2, "Laptop",   1200.0, 15.0, "refunded"),
            (105, 3, "Keyboard",  150.0,  0.0, "completed"),
            (106, 3, "Monitor",   450.0, 10.0, "pending"),
            (107, 4, "Laptop",   1400.0, 10.0, "completed"),
            (108, 4, "Keyboard",  120.0,  5.0, "completed"),
            (109, 5, "Mouse",      60.0,  0.0, "completed"),
            (110, 5, "Monitor",   350.0, 20.0, "refunded"),
        ]
        conn.executemany(
            "INSERT INTO orders VALUES (?, ?, ?, ?, ?, ?);",
            orders_data,
        )

        # 5. Verify row counts
        cust_count = conn.execute("SELECT COUNT(*) FROM customers;").fetchone()[0]
        ord_count = conn.execute("SELECT COUNT(*) FROM orders;").fetchone()[0]
        print(f"Created '{db_path}' -> customers: {cust_count} rows, orders: {ord_count} rows.")
    finally:
        conn.close()


if __name__ == "__main__":
    create_database()