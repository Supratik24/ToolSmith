"""Generate eval/data/* and eval/tasks.jsonl: 60 tasks in 3 rounds of 20 with auto-checkable answers.

Every expected value is computed here with plain Python, so checkers never rely on hand arithmetic.
Rounds share 5 themes (csv, text, finance, dates, plots) so later rounds can reuse earlier tools.

    python eval/make_tasks.py
"""
from __future__ import annotations

import csv
import json
import math
import random
import re
from datetime import date, timedelta
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"


# ----------------------------------------------------------------------------- data files
def write_csv(name: str, header: list[str], rows: list[list]) -> list[dict]:
    DATA.mkdir(exist_ok=True)
    with (DATA / name).open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)
    with (DATA / name).open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def make_data() -> dict:
    rnd = random.Random(42)
    regions, products = ["North", "South", "East", "West"], ["Pen", "Notebook", "Bag", "Lamp", "Bottle"]
    sales = write_csv("sales.csv", ["region", "product", "units", "price_inr"],
                      [[regions[i % 4], products[(i * 3) % 5], rnd.randint(5, 60), rnd.choice([20, 45, 80, 120, 250])]
                       for i in range(24)])
    depts = ["Engineering", "Sales", "HR", "Finance"]
    first = ["Asha", "Ravi", "Meera", "Karan", "Divya", "Arjun", "Neha", "Vikram", "Pooja", "Rahul", "Sneha", "Aman",
             "Isha", "Rohan", "Tara", "Kabir", "Lina", "Dev"]
    employees = write_csv("employees.csv", ["name", "dept", "salary", "join_date"],
                          [[n, depts[(i * 7) % 4], 30000 + 2500 * ((i * 5) % 17),
                            (date(2018, 1, 1) + timedelta(days=97 * i)).isoformat()] for i, n in enumerate(first)])
    temps = []
    for d in range(14):
        day = (date(2026, 6, 1) + timedelta(days=d)).isoformat()
        temps.append([day, "Pune", round(26 + 3 * math.sin(d / 2) + (d % 3) * 0.5, 1)])
        temps.append([day, "Mumbai", round(29 + 2 * math.cos(d / 3) + (d % 2) * 0.4, 1)])
    temps = write_csv("temps.csv", ["date", "city", "temp_c"], temps)
    prices = write_csv("prices_inr.csv", ["item", "price_inr"],
                       [["Notebook", 249], ["Backpack", 1899], ["Headphones", 2490], ["Water bottle", 415],
                        ["Desk lamp", 1245], ["Calculator", 830]])
    prices2 = write_csv("prices_inr_2.csv", ["item", "price_inr"],
                        [["Keyboard", 1350], ["Mouse", 540], ["Monitor", 11700], ["USB cable", 270], ["Webcam", 2880]])
    article = (
        "Data tools help people turn raw data into decisions. A small team can build a data pipeline in a week, "
        "but keeping the data clean takes much longer. Good tools make data checks automatic, so errors are caught "
        "early. When a tool is reused, the time spent building it pays off again and again. Reuse is the quiet "
        "engine of fast teams. The best teams write a tool once, test it well, and share it with everyone who "
        "works with data.\n")
    (DATA / "article.txt").write_text(article, encoding="utf-8")
    reviews = ["Good product, works as described", "Very good value for money", "Bad packaging but good item",
               "Not good, stopped working", "Excellent quality and fast delivery", "Good enough for the price",
               "Terrible support experience", "Good", "Would buy again, really good", "Average, nothing special"]
    (DATA / "reviews.txt").write_text("\n".join(reviews) + "\n", encoding="utf-8")
    return {"sales": sales, "employees": employees, "temps": temps, "prices": prices, "prices2": prices2,
            "article": article, "reviews": reviews}


# ----------------------------------------------------------------------------- helpers
def num(v, tol=0.01):
    return {"type": "number", "value": v, "tol": tol}


def text(*options):
    return {"type": "contains_any", "texts": list(options)}


def png():
    return {"type": "file", "ext": [".png", ".jpg", ".svg"]}


def emi(p, annual, months):
    r = annual / 12 / 100
    return round(p * r * (1 + r) ** months / ((1 + r) ** months - 1), 2)


def words(t):
    return len(t.split())


def word_count(t, w):
    return len(re.findall(rf"\b{w}\b", t, re.I))


def total(rows, col, where=None):
    return sum(float(r[col]) for r in rows if not where or all(r[k] == v for k, v in where.items()))


def group_max(rows, key, col):
    agg = {}
    for r in rows:
        agg[r[key]] = agg.get(r[key], 0) + float(r[col])
    return max(agg, key=agg.get)


def is_pal(s):
    c = re.sub(r"[^a-z0-9]", "", s.lower())
    return c == c[::-1]


def age(born, on):
    b, o = date.fromisoformat(born), date.fromisoformat(on)
    return o.year - b.year - ((o.month, o.day) < (b.month, b.day))


def is_prime(n):
    return n > 1 and all(n % k for k in range(2, int(n ** 0.5) + 1))


# ----------------------------------------------------------------------------- tasks
def make_tasks(d: dict) -> list[dict]:
    S, E, T, A = d["sales"], d["employees"], d["temps"], d["article"]
    R = "\n".join(d["reviews"])
    ci = lambda p, r, n: round(p * (1 + r / 100) ** n, 2)  # noqa: E731
    days = lambda a, b: (date.fromisoformat(b) - date.fromisoformat(a)).days  # noqa: E731
    add = lambda a, n: (date.fromisoformat(a) + timedelta(days=n)).isoformat()  # noqa: E731
    wd = lambda a: date.fromisoformat(a).strftime("%A")  # noqa: E731
    yes_no = lambda b: text("yes", "true", "is a palindrome") if b else text("no", "false", "not a palindrome")  # noqa
    revenue_region = {}
    for r in S:
        revenue_region[r["region"]] = revenue_region.get(r["region"], 0) + int(r["units"]) * int(r["price_inr"])

    rounds = [
        [  # round 1
            ("csv", "Read sales.csv and report the total of the units column.", ["sales.csv"], num(total(S, "units"))),
            ("csv", "What is the average price_inr in sales.csv? Round to 2 decimals.", ["sales.csv"],
             num(round(total(S, "price_inr") / len(S), 2))),
            ("csv", "How many rows in employees.csv have dept equal to Engineering?", ["employees.csv"],
             num(sum(r["dept"] == "Engineering" for r in E), 0)),
            ("csv", "In sales.csv, which region has the highest total units?", ["sales.csv"],
             text(group_max(S, "region", "units"))),
            ("text", "Count the words in article.txt (split on whitespace).", ["article.txt"], num(words(A), 0)),
            ("text", "How many times does the word 'data' appear in article.txt (case-insensitive, whole words)?",
             ["article.txt"], num(word_count(A, "data"), 0)),
            ("text", "Reverse the string 'ToolSmith builds tools' character by character.", [],
             text("ToolSmith builds tools"[::-1])),
            ("text", "Is 'A man a plan a canal Panama' a palindrome when ignoring case and spaces?", [],
             yes_no(is_pal("A man a plan a canal Panama"))),
            ("finance", "Compound interest: principal 10000, annual rate 8%, 5 years, compounded yearly. "
                        "What is the final amount (2 decimals)?", [], num(ci(10000, 8, 5))),
            ("finance", "What is the monthly EMI for a loan of 500000 at 9% annual interest for 60 months?", [],
             num(emi(500000, 9, 60))),
            ("finance", "Convert 2500 INR to USD at 1 USD = 83 INR (2 decimals).", [], num(round(2500 / 83, 2))),
            ("finance", "Compute the factorial of 12.", [], num(math.factorial(12), 0)),
            ("dates", "How many days are between 2026-01-15 and 2026-12-25?", [], num(days("2026-01-15", "2026-12-25"), 0)),
            ("dates", "What day of the week was 2024-02-29?", [], text(wd("2024-02-29"))),
            ("dates", "What date is 90 days after 2026-03-01? Answer in YYYY-MM-DD.", [], text(add("2026-03-01", 90))),
            ("dates", "How old in full years on 2026-12-14 is someone born on 1998-07-19?", [],
             num(age("1998-07-19", "2026-12-14"), 0)),
            ("plot", "Plot a bar chart of total units by region from sales.csv and save it as a PNG.", ["sales.csv"], png()),
            ("plot", "Plot a line chart of temp_c over date for the city Pune in temps.csv and save it as a PNG.",
             ["temps.csv"], png()),
            ("plot", "Plot a histogram of the salary column in employees.csv and save it as a PNG.",
             ["employees.csv"], png()),
            ("plot", "Make a pie chart of total units by product from sales.csv and save it as a PNG.",
             ["sales.csv"], png()),
        ],
        [  # round 2: same themes, new values -> tools should be reused
            ("csv", "Read employees.csv and report the total of the salary column.", ["employees.csv"],
             num(total(E, "salary"))),
            ("csv", "What is the average temp_c in temps.csv? Round to 2 decimals.", ["temps.csv"],
             num(round(total(T, "temp_c") / len(T), 2))),
            ("csv", "How many rows in sales.csv have region equal to South?", ["sales.csv"],
             num(sum(r["region"] == "South" for r in S), 0)),
            ("csv", "In employees.csv, which dept has the highest total salary?", ["employees.csv"],
             text(group_max(E, "dept", "salary"))),
            ("text", "Count the words in reviews.txt (split on whitespace).", ["reviews.txt"], num(words(R), 0)),
            ("text", "How many times does the word 'good' appear in reviews.txt (case-insensitive, whole words)?",
             ["reviews.txt"], num(word_count(R, "good"), 0)),
            ("text", "Reverse the string 'self improving agents' character by character.", [],
             text("self improving agents"[::-1])),
            ("text", "Is 'Was it a car or a cat I saw' a palindrome when ignoring case and spaces?", [],
             yes_no(is_pal("Was it a car or a cat I saw"))),
            ("finance", "Compound interest: principal 25000, annual rate 6.5%, 8 years, compounded yearly. "
                        "What is the final amount (2 decimals)?", [], num(ci(25000, 6.5, 8))),
            ("finance", "What is the monthly EMI for a loan of 1200000 at 8.5% annual interest for 240 months?", [],
             num(emi(1200000, 8.5, 240))),
            ("finance", "Convert 7200 INR to EUR at 1 EUR = 90 INR (2 decimals).", [], num(round(7200 / 90, 2))),
            ("finance", "Compute the factorial of 15.", [], num(math.factorial(15), 0)),
            ("dates", "How many days are between 2025-08-15 and 2026-01-26?", [], num(days("2025-08-15", "2026-01-26"), 0)),
            ("dates", "What day of the week was 2000-01-01?", [], text(wd("2000-01-01"))),
            ("dates", "What date is 45 days after 2026-12-14? Answer in YYYY-MM-DD.", [], text(add("2026-12-14", 45))),
            ("dates", "How old in full years on 2026-12-14 is someone born on 2004-12-15?", [],
             num(age("2004-12-15", "2026-12-14"), 0)),
            ("plot", "Plot a bar chart of total salary by dept from employees.csv and save it as a PNG.",
             ["employees.csv"], png()),
            ("plot", "Plot a line chart of temp_c over date for the city Mumbai in temps.csv and save it as a PNG.",
             ["temps.csv"], png()),
            ("plot", "Plot a histogram of the temp_c column in temps.csv and save it as a PNG.", ["temps.csv"], png()),
            ("plot", "Make a pie chart of total units by region from sales.csv and save it as a PNG.",
             ["sales.csv"], png()),
        ],
        [  # round 3: combinations of earlier capabilities
            ("csv", "In sales.csv, compute revenue as units * price_inr for each row and report the total revenue.",
             ["sales.csv"], num(sum(revenue_region.values()), 0.5)),
            ("csv", "In sales.csv, which region has the highest total revenue (units * price_inr)?", ["sales.csv"],
             text(max(revenue_region, key=revenue_region.get))),
            ("csv", "What is the average salary of the Sales dept in employees.csv? Round to 2 decimals.",
             ["employees.csv"], num(round(total(E, "salary", {"dept": "Sales"}) /
                                          sum(r["dept"] == "Sales" for r in E), 2))),
            ("csv", "How many products in prices_inr.csv cost more than 1000 INR?", ["prices_inr.csv"],
             num(sum(int(r["price_inr"]) > 1000 for r in d["prices"]), 0)),
            ("text", "Count the words in the string 'the quick brown fox jumps over the lazy dog'.", [], num(9, 0)),
            ("text", "How many times does the word 'the' appear in 'The cat and the hat sat on the mat'"
                     " (case-insensitive, whole words)?", [], num(3, 0)),
            ("text", "Reverse each word of 'tool library grows' but keep the word order.", [],
             text("loot yrarbil sworg")),
            ("text", "Is 'No lemon no melon' a palindrome when ignoring case and spaces?", [],
             yes_no(is_pal("No lemon no melon"))),
            ("finance", "Convert every price in prices_inr.csv to USD at 1 USD = 83 INR and report the total in USD "
                        "(2 decimals).", ["prices_inr.csv"],
             num(round(sum(int(r["price_inr"]) for r in d["prices"]) / 83, 2), 0.05)),
            ("finance", "Total EMI paid over the full term for 300000 at 10% for 36 months (EMI x months, 2 decimals)?",
             [], num(round(emi(300000, 10, 36) * 36, 2), 0.5)),
            ("finance", "Is 7919 a prime number?", [], text("yes", "true", "is a prime", "is prime") if is_prime(7919)
             else text("no", "false")),
            ("finance", "Compound interest: principal 50000, annual rate 7%, 10 years, compounded yearly. "
                        "How much interest is earned (final amount minus principal, 2 decimals)?", [],
             num(round(ci(50000, 7, 10) - 50000, 2), 0.05)),
            ("dates", "How many days from 2026-12-14 until 2027-03-01?", [], num(days("2026-12-14", "2027-03-01"), 0)),
            ("dates", "What day of the week is 2027-01-01?", [], text(wd("2027-01-01"))),
            ("dates", "In employees.csv, what is the earliest join_date?", ["employees.csv"],
             text(min(r["join_date"] for r in E))),
            ("dates", "How old in full years on 2026-12-14 is someone born on 1990-02-28?", [],
             num(age("1990-02-28", "2026-12-14"), 0)),
            ("plot", "Convert the prices in prices_inr.csv from INR to USD (1 USD = 83 INR) and plot a bar chart of "
                     "the USD prices.", ["prices_inr.csv"], png()),
            ("plot", "Plot a bar chart of the EUR prices for prices_inr_2.csv (1 EUR = 90 INR).", ["prices_inr_2.csv"],
             png()),
            ("plot", "Plot a bar chart of total revenue (units * price_inr) by region from sales.csv.", ["sales.csv"],
             png()),
            ("plot", "Plot a line chart of temp_c over date for both cities in temps.csv on one chart.",
             ["temps.csv"], png()),
        ],
    ]
    tasks = []
    for rnum, items in enumerate(rounds, start=1):
        for i, (theme, task, files, check) in enumerate(items, start=1):
            tasks.append({"id": f"r{rnum}-{i:02d}", "round": rnum, "theme": theme, "task": task, "files": files,
                          "check": check})
    assert len(tasks) == 60
    return tasks


if __name__ == "__main__":
    tasks = make_tasks(make_data())
    with (HERE / "tasks.jsonl").open("w", encoding="utf-8") as f:
        for t in tasks:
            f.write(json.dumps(t) + "\n")
    print(f"wrote {len(tasks)} tasks to {HERE / 'tasks.jsonl'} and data files to {DATA}")
