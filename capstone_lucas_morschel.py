
"""
ISM2411 Capstone - Florida Small-Business Loan Portfolio
Author: Lucas Camargo Morschel

Business Questions:
1. Which Florida regions have the strongest loan performance?
2. How does loan length relate to profitability?
3. Do businesses with different employee counts have different outcomes?
4. How do applications and default rates vary throughout 2025?

AI Disclosure:
ChatGPT assisted with explaining Python code, debugging errors after 
initial troubleshooting, and basic syntax boilerplate, while all 
analytical decisions, interpretations, and report writing were completed 
by the student.
"""

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

# 1. SET UP THE PROJECT

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
CHART_DIR = ROOT / "charts"

CHART_DIR.mkdir(exist_ok=True)

NAVY = "#19364a"
TEAL = "#087c77"
ORANGE = "#d26845"
GRAY = "#516576"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.titlesize": 12,
    "axes.titleweight": "bold",
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "axes.spines.top": False,
    "axes.spines.right": False,
})


def save_chart(filename):
    plt.savefig(
        CHART_DIR / filename,
        dpi=180,
        bbox_inches="tight",
        facecolor="white"
    )
    plt.close()
    print("Saved charts/" + filename)


def currency(value):
    return f"{'-' if value < 0 else '+'}${abs(value):,.2f}"


# 2. LOAD AND INSPECT THE DATA

raw = pd.read_csv(DATA_DIR / "capstone_finance.csv")

print("Original rows:", len(raw))
print("Duplicate rows:", int(raw.duplicated().sum()))

print("\nOriginal missing values:")
print(raw.isna().sum().to_string())

print("\nFirst five rows:")
print(raw.head())

print("\nData information:")
raw.info()


# 3. CLEAN THE DATA

df = raw.drop_duplicates().copy()

df.columns = (
    df.columns.str.strip()
    .str.lower()
    .str.replace(r"\s+", "_", regex=True)
)

# Standardize industry names.
df["industry"] = (
    df["industry"]
    .str.strip()
    .str.title()
    .replace({
        "Resturants": "Restaurants",
        "Constrction": "Construction"
    })
)

# Fill missing region names.
df["region"] = (
    df["region"]
    .fillna("Unknown")
    .str.strip()
    .str.title()
)

# Convert dates.
df["application_date"] = pd.to_datetime(
    df["application_date"],
    format="mixed",
    errors="coerce"
)

# Convert money columns to numbers.
for field in ["loan_amount", "profit"]:
    df[field] = pd.to_numeric(
        df[field]
        .astype("string")
        .str.replace("$", "", regex=False)
        .str.replace(",", "", regex=False),
        errors="coerce"
    )

# Convert credit scores and employee counts.
df["credit_score"] = pd.to_numeric(
    df["credit_score"], errors="coerce"
)

df["employees"] = pd.to_numeric(
    df["employees"], errors="coerce"
)

# Fix impossible employee values.
invalid_employee_count = int(
    (df["employees"] == 9999).sum()
)

df.loc[df["employees"] == 9999, "employees"] = np.nan

# Remove records missing required financial information.
pre_required = len(df)

df = df.dropna(
    subset=["loan_id", "loan_amount", "profit", "loan_status"]
)

df = df.loc[df["loan_amount"] > 0].copy()

print("\nCore-field exclusions:", pre_required - len(df))

# Identify defaulted loans.
df["is_default"] = (
    df["loan_status"] == "Default"
).astype(int)

# Validate the cleaned dataset.
assert df["loan_id"].is_unique
assert len(df) == 4960

# Save cleaned dataset.
df.to_csv(DATA_DIR / "clean_data.csv", index=False)

print("\nCleaned dataset saved!")
print("Cleaned rows:", len(df))

print("\nMissing values after cleaning:")
print(df.isna().sum())


# 4. PORTFOLIO OVERVIEW

n_loans = len(df)

n_defaults = int(df["is_default"].sum())

net_profit = float(df["profit"].sum())

default_rate = n_defaults / n_loans * 100

print("\n--- PORTFOLIO OVERVIEW ---")
print("Total loans:", n_loans)
print("Defaults:", n_defaults)
print("Default rate:", round(default_rate, 2), "%")
print("Net profit:", currency(net_profit))

print(
    "Missing or invalid dates:",
    int(df["application_date"].isna().sum())
)

print(
    "Unknown regions:",
    int(df["region"].eq("Unknown").sum())
)

print(
    "Invalid employee counts corrected:",
    invalid_employee_count
)


# 5. BUSINESS QUESTION 1
# Which Florida regions have the strongest loan performance?

print("\n--- BUSINESS QUESTION 1 ---")

regions = (
    df[df["region"] != "Unknown"]
    .groupby("region")
    .agg(
        loans=("loan_id", "size"),
        defaults=("is_default", "sum"),
        net_profit=("profit", "sum"),
        avg_profit=("profit", "mean")
    )
    .sort_values("avg_profit", ascending=False)
)

regions["default_pct"] = (
    regions["defaults"] / regions["loans"] * 100
)

print("\nRegional performance:")
print(regions.round(2).to_string())

# Create two charts side by side.
fig, (ax1, ax2) = plt.subplots(
    1, 2,
    figsize=(10.3, 3.65),
    gridspec_kw={"wspace": 0.32}
)

names = regions.index.tolist()
x = np.arange(len(names))

colors = [
    TEAL if value >= 0 else ORANGE
    for value in regions["avg_profit"]
]

bars = ax1.bar(
    x,
    regions["avg_profit"],
    color=colors
)

ax1.axhline(0, color=NAVY, linewidth=0.9)

ax1.set_xticks(
    x, names,
    rotation=23,
    ha="right",
    fontsize=8.8
)

ax1.set_title("Average recorded profit per loan")
ax1.set_ylabel("US dollars")

ax1.yaxis.set_major_formatter(
    FuncFormatter(lambda v, p: f"${v:,.0f}")
)

ax1.set_ylim(-750, 500)

for bar, value in zip(bars, regions["avg_profit"]):
    ax1.annotate(
        f"{'+' if value > 0 else '-'}${abs(value):,.0f}",
        (
            bar.get_x() + bar.get_width() / 2,
            value
        ),
        xytext=(0, 5 if value >= 0 else -15),
        textcoords="offset points",
        ha="center",
        fontsize=8.5
    )

bars2 = ax2.bar(
    x,
    regions["default_pct"],
    color=TEAL,
    alpha=0.9
)

ax2.set_xticks(
    x, names,
    rotation=23,
    ha="right",
    fontsize=8.8
)

ax2.set_title("Observed default share")
ax2.set_ylabel("Percentage of loans")
ax2.set_ylim(0, 15)

ax2.bar_label(
    bars2,
    labels=[
        f"{value:.1f}%"
        for value in regions["default_pct"]
    ],
    padding=3,
    fontsize=8.5
)

fig.suptitle(
    "1 | Florida Regions: Performance Is Not Uniform",
    fontsize=14,
    fontweight="bold",
    color=NAVY
)

fig.subplots_adjust(top=0.81, bottom=0.23)

save_chart("q1_regional_performance.png")


# 6. BUSINESS QUESTION 2
# How does original loan length relate to profitability?

print("\n--- BUSINESS QUESTION 2 ---")

terms = (
    df.groupby("term_months")
    .agg(
        loans=("loan_id", "size"),
        defaults=("is_default", "sum"),
        net_profit=("profit", "sum"),
        avg_profit=("profit", "mean")
    )
    .sort_index()
)

terms["default_pct"] = (
    terms["defaults"] / terms["loans"] * 100
)

print("\nLoan term performance:")
print(terms.round(2).to_string())

fig, ax = plt.subplots(figsize=(10.4, 3.6))

x = np.arange(len(terms))

colors = [
    TEAL if value > 0 else ORANGE
    for value in terms["avg_profit"]
]

bars = ax.bar(
    x,
    terms["avg_profit"],
    color=colors,
    width=0.57
)

ax.axhline(0, color=NAVY, linewidth=0.9)

ax.set_xticks(
    x,
    [f"{int(term)} mo" for term in terms.index]
)

ax.set_title(
    "2 | Recorded Profit Varies by Original Loan Term",
    color=NAVY,
    fontsize=14
)

ax.set_ylabel("Average recorded profit per loan (USD)")

ax.yaxis.set_major_formatter(
    FuncFormatter(lambda v, p: f"${v:,.0f}")
)

ax.set_ylim(-1850, 1500)

for bar, avg, count in zip(
    bars,
    terms["avg_profit"],
    terms["loans"]
):
    ax.annotate(
        f"{'+' if avg > 0 else '-'}${abs(avg):,.0f}",
        (
            bar.get_x() + bar.get_width() / 2,
            avg
        ),
        xytext=(0, 6 if avg > 0 else -16),
        textcoords="offset points",
        ha="center",
        fontsize=9
    )

    ax.text(
        bar.get_x() + bar.get_width() / 2,
        -1750,
        f"n={count:,}",
        ha="center",
        color=GRAY,
        fontsize=8.5
    )

fig.tight_layout(pad=1.25)

save_chart("q2_loan_terms.png")


# 7. BUSINESS QUESTION 3
# Do different employee counts relate to loan outcomes?

print("\n--- BUSINESS QUESTION 3 ---")

employee_labels = [
    "0-4",
    "5-9",
    "10-19",
    "20-49",
    "50+"
]

valid_employees = df.dropna(
    subset=["employees"]
).copy()

valid_employees["employee_group"] = pd.cut(
    valid_employees["employees"],
    bins=[-1, 4, 9, 19, 49, float("inf")],
    labels=employee_labels
)

headcounts = (
    valid_employees
    .groupby("employee_group", observed=True)
    .agg(
        loans=("loan_id", "size"),
        defaults=("is_default", "sum"),
        avg_profit=("profit", "mean"),
        avg_loan=("loan_amount", "mean")
    )
    .reindex(employee_labels)
)

headcounts["default_pct"] = (
    headcounts["defaults"] /
    headcounts["loans"] * 100
)

print("\nPerformance by employee count:")
print(headcounts.round(2).to_string())

fig, (ax1, ax2) = plt.subplots(
    1, 2,
    figsize=(10.3, 3.55),
    gridspec_kw={"wspace": 0.35}
)

x = np.arange(len(headcounts))

colors = [
    TEAL if value >= 0 else ORANGE
    for value in headcounts["avg_profit"]
]

bars = ax1.bar(
    x,
    headcounts["avg_profit"],
    color=colors
)

ax1.axhline(0, color=NAVY, linewidth=0.9)

ax1.set_xticks(x, employee_labels)
ax1.set_title("Average recorded profit")
ax1.set_ylabel("USD per loan")
ax1.set_ylim(-1120, 1250)

for bar, value in zip(
    bars,
    headcounts["avg_profit"]
):
    ax1.annotate(
        f"{'+' if value > 0 else '-'}${abs(value):,.0f}",
        (
            bar.get_x() + bar.get_width() / 2,
            value
        ),
        xytext=(0, 5 if value >= 0 else -14),
        textcoords="offset points",
        ha="center",
        fontsize=8.3
    )

bars2 = ax2.bar(
    x,
    headcounts["default_pct"],
    color=TEAL
)

ax2.set_xticks(x, employee_labels)
ax2.set_title("Observed default share")
ax2.set_ylabel("Percentage of loans")
ax2.set_ylim(0, 15)

ax2.bar_label(
    bars2,
    labels=[
        f"{value:.1f}%"
        for value in headcounts["default_pct"]
    ],
    padding=3,
    fontsize=8.5
)

fig.suptitle(
    "3 | Borrower Workforce Size and Recorded Outcomes",
    fontsize=14,
    fontweight="bold",
    color=NAVY
)

fig.text(
    0.5,
    0.02,
    "Employee counts grouped for descriptive comparison "
    "(3 invalid values excluded)",
    ha="center",
    fontsize=8.5,
    color=GRAY
)

fig.subplots_adjust(top=0.81, bottom=0.19)

save_chart("q3_employees.png")


# 8. BUSINESS QUESTION 4
# How do applications and defaults vary throughout 2025?

print("\n--- BUSINESS QUESTION 4 ---")

valid_dates = df.dropna(
    subset=["application_date"]
).copy()

valid_dates["month"] = (
    valid_dates["application_date"]
    .dt.to_period("M")
)

months = (
    valid_dates.groupby("month")
    .agg(
        applications=("loan_id", "size"),
        defaults=("is_default", "sum"),
        avg_profit=("profit", "mean")
    )
    .sort_index()
)

months["default_pct"] = (
    months["defaults"] /
    months["applications"] * 100
)

print("\nMonthly application results:")
print(months.round(2).to_string())

fig, (ax1, ax2) = plt.subplots(
    1, 2,
    figsize=(10.3, 3.65),
    gridspec_kw={"wspace": 0.32}
)

labels = [
    str(month).split("-")[1]
    for month in months.index
]

x = np.arange(len(months))

ax1.bar(
    x,
    months["applications"],
    color=TEAL
)

ax1.set_xticks(x, labels, fontsize=8.5)
ax1.set_title("Applications by month")
ax1.set_xlabel("Month of 2025")
ax1.set_ylabel("Number of loans")
ax1.set_ylim(0, 690)

ax2.plot(
    x,
    months["default_pct"],
    marker="o",
    color=ORANGE,
    linewidth=2.3,
    markersize=4.5
)

ax2.set_xticks(x, labels, fontsize=8.5)

ax2.set_title(
    "Observed default share by application month"
)

ax2.set_xlabel("Month of 2025")
ax2.set_ylabel("Default share (%)")
ax2.set_ylim(0, 17)

ax2.yaxis.set_major_formatter(
    FuncFormatter(lambda v, p: f"{v:.0f}%")
)

for ax in (ax1, ax2):
    ax.grid(
        axis="y",
        color="#e3e9ec",
        linewidth=0.6
    )

fig.suptitle(
    "4 | Applications and Observed Defaults Across 2025",
    fontsize=14,
    fontweight="bold",
    color=NAVY
)

fig.subplots_adjust(top=0.81, bottom=0.20)

save_chart("q4_monthly_pattern.png")


# 9. SAVE SUMMARY TABLES

summaries = [
    ("regional_summary", regions),
    ("term_summary", terms),
    ("employees_summary", headcounts),
    ("monthly_summary", months)
]

for name, frame in summaries:
    frame.to_csv(
        DATA_DIR / f"{name}.csv",
        float_format="%.5f"
    )

print("\n--- PROJECT COMPLETE ---")
print("Cleaned dataset saved.")
print("Four summary tables saved.")
print("Four charts saved in the charts folder.")
print("All business questions analyzed successfully.")
