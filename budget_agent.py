"""Budget AI Agent - FastAPI server with Claude API function calling."""

import calendar
import json
import logging
import sqlite3
import traceback
from collections import defaultdict
from contextlib import contextmanager
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

TIMEZONE = ZoneInfo("America/New_York")
from pathlib import Path
from statistics import mean, stdev

import base64
import os

import anthropic
from fastapi import FastAPI, File, Form, HTTPException, Query, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, PlainTextResponse, StreamingResponse
from pydantic import BaseModel

# ---------------------------------------------------------------------------
# Logging setup
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("budget_agent")

# ---------------------------------------------------------------------------
# Database setup
# ---------------------------------------------------------------------------
DB_PATH = Path(__file__).parent / "budget.db"

MAX_AGENT_ITERATIONS = 10  # safety valve for the agentic loop


@contextmanager
def get_db():
    """Context manager that opens a SQLite connection and guarantees cleanup."""
    conn = sqlite3.connect(str(DB_PATH))
    conn.row_factory = sqlite3.Row
    try:
        yield conn
    except sqlite3.Error:
        conn.rollback()
        raise
    else:
        conn.commit()
    finally:
        conn.close()


def init_db() -> None:
    """Create tables if they don't exist."""
    try:
        with get_db() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS expenses (
                    id          INTEGER PRIMARY KEY AUTOINCREMENT,
                    amount      REAL    NOT NULL,
                    category    TEXT    NOT NULL,
                    description TEXT,
                    created_at  TEXT    NOT NULL DEFAULT (datetime('now'))
                );
                CREATE TABLE IF NOT EXISTS budget_limits (
                    category      TEXT PRIMARY KEY,
                    monthly_limit REAL NOT NULL
                );
                CREATE TABLE IF NOT EXISTS savings_goals (
                    id              INTEGER PRIMARY KEY AUTOINCREMENT,
                    name            TEXT    NOT NULL,
                    target_amount   REAL    NOT NULL,
                    current_amount  REAL    NOT NULL DEFAULT 0,
                    monthly_target  REAL,
                    created_at      TEXT    NOT NULL DEFAULT (datetime('now'))
                );
                CREATE TABLE IF NOT EXISTS user_profile (
                    key   TEXT PRIMARY KEY,
                    value TEXT NOT NULL
                );
                """
            )
        logger.info("Database initialised at %s", DB_PATH)
    except sqlite3.Error as e:
        logger.error("Failed to initialise database: %s", e)
        raise


init_db()

# ---------------------------------------------------------------------------
# Input validation helpers
# ---------------------------------------------------------------------------


def _validate_amount(amount: float) -> float:
    """Ensure amount is a positive, finite number."""
    if not isinstance(amount, (int, float)):
        raise ValueError(f"Amount must be a number, got {type(amount).__name__}")
    if amount <= 0:
        raise ValueError(f"Amount must be positive, got {amount}")
    if amount > 1_000_000:
        raise ValueError(f"Amount seems unreasonably large: ${amount:,.2f}")
    return float(amount)


def _validate_category(category: str) -> str:
    """Sanitise and validate a category string."""
    if not isinstance(category, str) or not category.strip():
        raise ValueError("Category must be a non-empty string")
    cleaned = category.lower().strip()
    if len(cleaned) > 50:
        raise ValueError("Category name must be 50 characters or fewer")
    return cleaned


# ---------------------------------------------------------------------------
# Tool implementations
# ---------------------------------------------------------------------------


def log_expense(amount: float, category: str, description: str = "", expense_date: str = "") -> dict:
    """Record a new expense and return proactive budget warning if applicable."""
    logger.info("log_expense called: amount=%s category=%s expense_date=%s", amount, category, expense_date)
    amount = _validate_amount(amount)
    category = _validate_category(category)
    description = str(description).strip()[:200]

    # If a specific date was provided, validate and use it as created_at
    custom_ts = None
    if expense_date:
        try:
            parsed = datetime.strptime(str(expense_date).strip(), "%Y-%m-%d")
            custom_ts = parsed.isoformat()
        except ValueError:
            return {"status": "error", "message": f"Invalid expense_date '{expense_date}'. Use YYYY-MM-DD format."}

    with get_db() as conn:
        if custom_ts:
            conn.execute(
                "INSERT INTO expenses (amount, category, description, created_at) VALUES (?, ?, ?, ?)",
                (amount, category, description, custom_ts),
            )
        else:
            conn.execute(
                "INSERT INTO expenses (amount, category, description) VALUES (?, ?, ?)",
                (amount, category, description),
            )

        # --- Proactive budget warning ---
        since = datetime.utcnow().replace(day=1).isoformat()
        row = conn.execute(
            "SELECT COALESCE(SUM(amount), 0) AS spent "
            "FROM expenses WHERE category = ? AND created_at >= ?",
            (category, since),
        ).fetchone()
        spent = row["spent"]

        limit_row = conn.execute(
            "SELECT monthly_limit FROM budget_limits WHERE category = ?",
            (category,),
        ).fetchone()

    msg = f"Logged ${amount:.2f} for '{category}'" + (
        f" ({description})" if description else ""
    )

    result = {"status": "success", "message": msg, "category": category, "amount": amount}

    # Attach budget warning if a limit exists
    if limit_row:
        limit = limit_row["monthly_limit"]
        pct = (spent / limit * 100) if limit > 0 else 0
        remaining = limit - spent
        result["budget_status"] = {
            "spent_this_month": round(spent, 2),
            "monthly_limit": round(limit, 2),
            "percent_used": round(pct, 1),
            "remaining": round(remaining, 2),
        }
        if pct >= 100:
            result["budget_warning"] = (
                f"🚨 OVER BUDGET! You've spent ${spent:.2f} of your ${limit:.2f} "
                f"{category} budget — ${abs(remaining):.2f} over limit!"
            )
        elif pct >= 85:
            result["budget_warning"] = (
                f"🔴 CRITICAL: {pct:.0f}% of your {category} budget used. "
                f"Only ${remaining:.2f} left for the rest of the month!"
            )
        elif pct >= 70:
            result["budget_warning"] = (
                f"🟡 HEADS UP: You've now used {pct:.0f}% of your ${limit:.2f} "
                f"{category} budget. ${remaining:.2f} remaining."
            )
        else:
            result["budget_info"] = (
                f"✅ {category} budget on track: ${spent:.2f} / ${limit:.2f} ({pct:.0f}%)"
            )
    else:
        result["budget_info"] = f"No budget set for '{category}'. Consider setting one!"

    # --- Proactive daily spending alert ---
    daily = check_daily_spending()
    if daily.get("alert") in ("HIGH", "MEDIUM"):
        result["daily_alert"] = daily["message"]

    logger.info("log_expense: %s (budget pct: %s)", msg,
                result.get("budget_status", {}).get("percent_used", "N/A"))
    return result


def get_summary(period: str = "month") -> dict:
    """Return spending summary for the given period (week / month / all)."""
    period = str(period).lower().strip()
    if period not in ("week", "month", "all"):
        period = "month"
        logger.warning("get_summary: invalid period, defaulting to 'month'")

    now = datetime.utcnow()
    if period == "week":
        since = (now - timedelta(days=7)).isoformat()
    elif period == "month":
        since = now.replace(day=1).isoformat()
    else:
        since = "2000-01-01"

    with get_db() as conn:
        rows = conn.execute(
            """
            SELECT category, SUM(amount) AS total, COUNT(*) AS count
            FROM expenses
            WHERE created_at >= ?
            GROUP BY category
            ORDER BY total DESC
            """,
            (since,),
        ).fetchall()

    categories = {
        r["category"]: {"total": r["total"], "count": r["count"]} for r in rows
    }
    grand_total = sum(c["total"] for c in categories.values())
    logger.info("get_summary: period=%s  total=$%.2f  categories=%d", period, grand_total, len(categories))
    return {"period": period, "total": grand_total, "by_category": categories}


def check_budget(category: str) -> dict:
    """Check spending vs budget limit for a category."""
    category = _validate_category(category)
    since = datetime.utcnow().replace(day=1).isoformat()

    with get_db() as conn:
        row = conn.execute(
            "SELECT COALESCE(SUM(amount), 0) AS spent "
            "FROM expenses WHERE category = ? AND created_at >= ?",
            (category, since),
        ).fetchone()
        spent = row["spent"]

        limit_row = conn.execute(
            "SELECT monthly_limit FROM budget_limits WHERE category = ?",
            (category,),
        ).fetchone()

    if limit_row is None:
        msg = f"No budget limit set for '{category}'. Spent ${spent:.2f} this month."
        logger.info("check_budget: %s", msg)
        return {"category": category, "spent": spent, "limit": None, "message": msg}

    limit = limit_row["monthly_limit"]
    remaining = limit - spent
    pct = (spent / limit * 100) if limit > 0 else 0

    # Smart alert levels
    if pct >= 100:
        alert = "over_budget"
        alert_msg = f"ALERT: You've exceeded your {category} budget by ${abs(remaining):.2f}!"
    elif pct >= 85:
        alert = "critical"
        alert_msg = f"WARNING: You've used {pct:.0f}% of your {category} budget. Only ${remaining:.2f} left!"
    elif pct >= 70:
        alert = "warning"
        alert_msg = f"Heads up: You've used {pct:.0f}% of your {category} budget."
    else:
        alert = "healthy"
        alert_msg = f"You're on track with {category} spending."

    msg = (
        f"'{category}': spent ${spent:.2f} of ${limit:.2f} limit "
        f"(${abs(remaining):.2f} {'over' if remaining < 0 else 'remaining'})"
    )
    logger.info("check_budget: %s [%s]", msg, alert)
    return {
        "category": category,
        "spent": spent,
        "limit": limit,
        "remaining": remaining,
        "percent_used": round(pct, 1),
        "over_budget": remaining < 0,
        "alert_level": alert,
        "alert_message": alert_msg,
        "message": msg,
    }


def set_budget(category: str, monthly_limit: float) -> dict:
    """Set or update the monthly budget limit for a category."""
    category = _validate_category(category)
    monthly_limit = _validate_amount(monthly_limit)

    with get_db() as conn:
        conn.execute(
            "INSERT OR REPLACE INTO budget_limits (category, monthly_limit) VALUES (?, ?)",
            (category, monthly_limit),
        )

    msg = f"Budget for '{category}' set to ${monthly_limit:.2f}/month"
    logger.info("set_budget: %s", msg)
    return {"status": "success", "message": msg}


def get_categories() -> dict:
    """List all known expense categories with their totals and budget limits."""
    with get_db() as conn:
        rows = conn.execute(
            """
            SELECT e.category,
                   SUM(e.amount)  AS total_spent,
                   COUNT(*)       AS count,
                   b.monthly_limit
            FROM expenses e
            LEFT JOIN budget_limits b ON e.category = b.category
            GROUP BY e.category
            ORDER BY total_spent DESC
            """
        ).fetchall()

    categories = [
        {
            "category": r["category"],
            "total_spent": r["total_spent"],
            "expense_count": r["count"],
            "monthly_limit": r["monthly_limit"],
        }
        for r in rows
    ]
    logger.info("get_categories: returned %d categories", len(categories))
    return {"categories": categories}


def get_spending_trends() -> dict:
    """Compare this month's spending to last month's, with per-category breakdown."""
    now = datetime.utcnow()
    this_month_start = now.replace(day=1).isoformat()

    # Last month boundaries
    first_of_this_month = now.replace(day=1)
    last_month_end = first_of_this_month - timedelta(days=1)
    last_month_start = last_month_end.replace(day=1).isoformat()
    last_month_end_iso = first_of_this_month.isoformat()

    with get_db() as conn:
        # This month totals by category
        this_rows = conn.execute(
            "SELECT category, SUM(amount) AS total FROM expenses "
            "WHERE created_at >= ? GROUP BY category",
            (this_month_start,),
        ).fetchall()

        # Last month totals by category
        last_rows = conn.execute(
            "SELECT category, SUM(amount) AS total FROM expenses "
            "WHERE created_at >= ? AND created_at < ? GROUP BY category",
            (last_month_start, last_month_end_iso),
        ).fetchall()

    this_map = {r["category"]: r["total"] for r in this_rows}
    last_map = {r["category"]: r["total"] for r in last_rows}
    this_total = sum(this_map.values())
    last_total = sum(last_map.values())

    if last_total > 0:
        change_pct = round((this_total - last_total) / last_total * 100, 1)
    else:
        change_pct = 100.0 if this_total > 0 else 0.0

    # Per-category trends
    all_cats = sorted(set(list(this_map.keys()) + list(last_map.keys())))
    category_trends = []
    for cat in all_cats:
        curr = this_map.get(cat, 0)
        prev = last_map.get(cat, 0)
        if prev > 0:
            cat_change = round((curr - prev) / prev * 100, 1)
        else:
            cat_change = 100.0 if curr > 0 else 0.0
        category_trends.append({
            "category": cat,
            "this_month": curr,
            "last_month": prev,
            "change_percent": cat_change,
        })

    logger.info("get_spending_trends: this=$%.2f last=$%.2f change=%.1f%%", this_total, last_total, change_pct)
    return {
        "this_month_total": this_total,
        "last_month_total": last_total,
        "change_percent": change_pct,
        "direction": "up" if change_pct > 0 else "down" if change_pct < 0 else "flat",
        "category_trends": category_trends,
    }


def set_savings_goal(name: str, target_amount: float, monthly_target: float = 0) -> dict:
    """Create or update a savings goal."""
    name = name.strip()
    if not name:
        raise ValueError("Goal name cannot be empty")
    target_amount = _validate_amount(target_amount)
    monthly_target = float(monthly_target) if monthly_target else 0

    with get_db() as conn:
        existing = conn.execute(
            "SELECT id FROM savings_goals WHERE LOWER(name) = ?", (name.lower(),)
        ).fetchone()
        if existing:
            conn.execute(
                "UPDATE savings_goals SET target_amount = ?, monthly_target = ? WHERE id = ?",
                (target_amount, monthly_target, existing["id"]),
            )
            msg = f"Updated savings goal '{name}': target ${target_amount:.2f}"
        else:
            conn.execute(
                "INSERT INTO savings_goals (name, target_amount, monthly_target) VALUES (?, ?, ?)",
                (name, target_amount, monthly_target),
            )
            msg = f"Created savings goal '{name}': target ${target_amount:.2f}"

    if monthly_target > 0:
        months_needed = target_amount / monthly_target
        msg += f" (saving ${monthly_target:.2f}/month = ~{months_needed:.0f} months)"

    logger.info("set_savings_goal: %s", msg)
    return {"status": "success", "message": msg}


def add_to_savings(name: str, amount: float) -> dict:
    """Add money to a savings goal."""
    amount = _validate_amount(amount)
    name = name.strip()

    with get_db() as conn:
        goal = conn.execute(
            "SELECT * FROM savings_goals WHERE LOWER(name) = ?", (name.lower(),)
        ).fetchone()
        if not goal:
            return {"error": f"No savings goal named '{name}' found."}

        new_amount = goal["current_amount"] + amount
        conn.execute(
            "UPDATE savings_goals SET current_amount = ? WHERE id = ?",
            (new_amount, goal["id"]),
        )

    remaining = goal["target_amount"] - new_amount
    pct = (new_amount / goal["target_amount"] * 100) if goal["target_amount"] > 0 else 0
    msg = (
        f"Added ${amount:.2f} to '{name}'. "
        f"Progress: ${new_amount:.2f} / ${goal['target_amount']:.2f} ({pct:.0f}%). "
    )
    if remaining > 0:
        msg += f"${remaining:.2f} to go!"
    else:
        msg += "Goal reached!"

    logger.info("add_to_savings: %s", msg)
    return {"status": "success", "message": msg}


def get_recommendations() -> dict:
    """Analyse spending patterns and generate smart recommendations."""
    now = datetime.utcnow()
    this_month_start = now.replace(day=1).isoformat()
    first_of_this_month = now.replace(day=1)
    last_month_end = first_of_this_month - timedelta(days=1)
    last_month_start = last_month_end.replace(day=1).isoformat()
    last_month_end_iso = first_of_this_month.isoformat()

    with get_db() as conn:
        # This month by category
        this_rows = conn.execute(
            "SELECT category, SUM(amount) AS total, COUNT(*) AS count FROM expenses "
            "WHERE created_at >= ? GROUP BY category ORDER BY total DESC",
            (this_month_start,),
        ).fetchall()

        # Last month by category
        last_rows = conn.execute(
            "SELECT category, SUM(amount) AS total FROM expenses "
            "WHERE created_at >= ? AND created_at < ? GROUP BY category",
            (last_month_start, last_month_end_iso),
        ).fetchall()

        # Budget limits
        limits = conn.execute("SELECT * FROM budget_limits").fetchall()

        # Savings goals
        goals = conn.execute("SELECT * FROM savings_goals").fetchall()

    this_map = {r["category"]: {"total": r["total"], "count": r["count"]} for r in this_rows}
    last_map = {r["category"]: r["total"] for r in last_rows}
    limit_map = {r["category"]: r["monthly_limit"] for r in limits}
    this_total = sum(v["total"] for v in this_map.values())

    recommendations = []

    # 1. Categories with no budget set
    for cat, data in this_map.items():
        if cat not in limit_map:
            suggested = round(data["total"] * 1.2 / 50) * 50  # round to nearest 50
            if suggested < 50:
                suggested = 50
            recommendations.append({
                "type": "set_budget",
                "priority": "medium",
                "message": f"No budget set for '{cat}'. You've spent ${data['total']:.2f} this month. "
                           f"Consider setting a budget of ${suggested:.0f}.",
            })

    # 2. Categories approaching or over budget
    for cat, limit in limit_map.items():
        spent = this_map.get(cat, {}).get("total", 0)
        pct = (spent / limit * 100) if limit > 0 else 0
        if pct > 100:
            recommendations.append({
                "type": "over_budget",
                "priority": "high",
                "message": f"You've EXCEEDED your '{cat}' budget (${spent:.2f} / ${limit:.2f}). "
                           f"Consider reducing spending or increasing budget to ${round(spent * 1.1 / 50) * 50:.0f}.",
            })
        elif pct >= 70:
            days_in_month = 30
            day_of_month = now.day
            days_left = max(days_in_month - day_of_month, 1)
            daily_remaining = (limit - spent) / days_left
            recommendations.append({
                "type": "approaching_budget",
                "priority": "medium",
                "message": f"'{cat}' is at {pct:.0f}% of budget. "
                           f"You have ${limit - spent:.2f} left for {days_left} days "
                           f"(~${daily_remaining:.2f}/day).",
            })

    # 3. Spending spikes vs last month
    for cat, data in this_map.items():
        last = last_map.get(cat, 0)
        if last > 0:
            change = ((data["total"] - last) / last) * 100
            if change > 50:
                recommendations.append({
                    "type": "spending_spike",
                    "priority": "medium",
                    "message": f"'{cat}' spending is up {change:.0f}% vs last month "
                               f"(${data['total']:.2f} vs ${last:.2f}). Worth reviewing?",
                })

    # 4. Savings goals progress
    for goal in goals:
        if goal["target_amount"] > 0:
            pct = (goal["current_amount"] / goal["target_amount"]) * 100
            remaining = goal["target_amount"] - goal["current_amount"]
            if pct < 25 and goal["monthly_target"] > 0:
                recommendations.append({
                    "type": "savings",
                    "priority": "low",
                    "message": f"Savings goal '{goal['name']}' is at {pct:.0f}%. "
                               f"${remaining:.2f} to go. Keep saving ${goal['monthly_target']:.2f}/month!",
                })

    if not recommendations:
        recommendations.append({
            "type": "positive",
            "priority": "low",
            "message": "Great job! Your spending looks healthy. Keep it up!",
        })

    # Sort by priority
    priority_order = {"high": 0, "medium": 1, "low": 2}
    recommendations.sort(key=lambda r: priority_order.get(r["priority"], 3))

    logger.info("get_recommendations: generated %d recommendations", len(recommendations))
    return {
        "recommendations": recommendations,
        "total_this_month": this_total,
        "categories_tracked": len(this_map),
        "budgets_set": len(limit_map),
    }


def detect_recurring_expenses() -> dict:
    """Analyse expense history to find recurring spending patterns."""
    with get_db() as conn:
        rows = conn.execute(
            "SELECT amount, category, description, created_at "
            "FROM expenses ORDER BY created_at ASC"
        ).fetchall()

    if len(rows) < 3:
        return {"recurring": [], "message": "Not enough expense data to detect patterns yet."}

    # Group expenses by (category, approximate amount) to find repeats
    # "Approximate" = amounts within 20% of each other
    category_expenses: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        category_expenses[r["category"]].append({
            "amount": r["amount"],
            "description": r["description"] or "",
            "date": r["created_at"],
        })

    recurring = []

    for cat, expenses in category_expenses.items():
        if len(expenses) < 2:
            continue

        # Cluster by similar amounts (within 20%)
        amount_clusters: list[list[dict]] = []
        for exp in expenses:
            placed = False
            for cluster in amount_clusters:
                avg_amt = mean(e["amount"] for e in cluster)
                if abs(exp["amount"] - avg_amt) / max(avg_amt, 0.01) <= 0.20:
                    cluster.append(exp)
                    placed = True
                    break
            if not placed:
                amount_clusters.append([exp])

        for cluster in amount_clusters:
            if len(cluster) < 2:
                continue

            amounts = [e["amount"] for e in cluster]
            avg_amount = round(mean(amounts), 2)
            dates = sorted(e["date"] for e in cluster)

            # Calculate average interval between occurrences
            if len(dates) >= 2:
                date_objs = []
                for d in dates:
                    try:
                        date_objs.append(datetime.fromisoformat(d.replace("Z", "")))
                    except (ValueError, TypeError):
                        continue

                if len(date_objs) >= 2:
                    intervals = [
                        (date_objs[i + 1] - date_objs[i]).days
                        for i in range(len(date_objs) - 1)
                    ]
                    avg_interval = round(mean(intervals), 1)

                    # Classify the frequency
                    if 5 <= avg_interval <= 9:
                        frequency = "weekly"
                    elif 12 <= avg_interval <= 18:
                        frequency = "biweekly"
                    elif 25 <= avg_interval <= 35:
                        frequency = "monthly"
                    elif avg_interval < 5:
                        frequency = f"every ~{avg_interval:.0f} days"
                    else:
                        frequency = f"every ~{avg_interval:.0f} days"

                    desc_samples = list({e["description"] for e in cluster if e["description"]})

                    recurring.append({
                        "category": cat,
                        "average_amount": avg_amount,
                        "occurrences": len(cluster),
                        "frequency": frequency,
                        "avg_interval_days": avg_interval,
                        "descriptions": desc_samples[:3],
                        "suggestion": (
                            f"I noticed you spend ~${avg_amount:.2f} on {cat} "
                            f"{frequency} ({len(cluster)} times). "
                            f"Want me to track this as a recurring expense?"
                        ),
                    })

    # Sort by occurrences
    recurring.sort(key=lambda r: r["occurrences"], reverse=True)

    logger.info("detect_recurring_expenses: found %d patterns", len(recurring))
    return {
        "recurring": recurring,
        "total_patterns": len(recurring),
        "message": (
            f"Found {len(recurring)} recurring spending pattern(s)."
            if recurring
            else "No clear recurring patterns detected yet. Keep logging expenses!"
        ),
    }


def analyze_spending_patterns() -> dict:
    """Detect unusual or anomalous spending compared to historical averages."""
    now = datetime.utcnow()
    # Look at the last 90 days for baseline
    baseline_start = (now - timedelta(days=90)).isoformat()
    this_week_start = (now - timedelta(days=7)).isoformat()
    last_week_start = (now - timedelta(days=14)).isoformat()

    with get_db() as conn:
        # All expenses in last 90 days, grouped by category and week
        all_rows = conn.execute(
            "SELECT amount, category, description, created_at "
            "FROM expenses WHERE created_at >= ? ORDER BY created_at",
            (baseline_start,),
        ).fetchall()

        # This week's expenses
        this_week_rows = conn.execute(
            "SELECT amount, category, description, created_at "
            "FROM expenses WHERE created_at >= ?",
            (this_week_start,),
        ).fetchall()

        # Last week's expenses
        last_week_rows = conn.execute(
            "SELECT amount, category, description, created_at "
            "FROM expenses WHERE created_at >= ? AND created_at < ?",
            (last_week_start, this_week_start),
        ).fetchall()

    # Build weekly averages per category
    category_weekly: dict[str, list[float]] = defaultdict(list)
    week_buckets: dict[str, dict[str, float]] = defaultdict(lambda: defaultdict(float))

    for r in all_rows:
        try:
            dt = datetime.fromisoformat(r["created_at"].replace("Z", ""))
            week_key = dt.strftime("%Y-W%W")
            week_buckets[week_key][r["category"]] += r["amount"]
        except (ValueError, TypeError):
            continue

    for week_key, cats in week_buckets.items():
        for cat, total in cats.items():
            category_weekly[cat].append(total)

    anomalies = []
    insights = []

    # Check this week's spending per category vs historical average
    this_week_by_cat: dict[str, float] = defaultdict(float)
    for r in this_week_rows:
        this_week_by_cat[r["category"]] += r["amount"]

    for cat, this_week_total in this_week_by_cat.items():
        history = category_weekly.get(cat, [])
        if len(history) >= 2:
            avg = mean(history)
            if avg > 0:
                ratio = this_week_total / avg
                if ratio >= 2.0:
                    anomalies.append({
                        "type": "spending_spike",
                        "severity": "high" if ratio >= 3.0 else "medium",
                        "category": cat,
                        "this_week": round(this_week_total, 2),
                        "weekly_average": round(avg, 2),
                        "multiplier": round(ratio, 1),
                        "message": (
                            f"You spent ${this_week_total:.2f} on {cat} this week — "
                            f"that's {ratio:.1f}x your normal weekly average of ${avg:.2f}!"
                        ),
                    })
                elif ratio <= 0.3 and avg >= 10:
                    insights.append({
                        "type": "spending_drop",
                        "category": cat,
                        "this_week": round(this_week_total, 2),
                        "weekly_average": round(avg, 2),
                        "message": (
                            f"Great restraint on {cat}! Only ${this_week_total:.2f} "
                            f"this week vs your ${avg:.2f} average."
                        ),
                    })

    # Check for unusually large single transactions
    if all_rows:
        all_amounts = [r["amount"] for r in all_rows]
        avg_txn = mean(all_amounts)
        if len(all_amounts) >= 3:
            std_txn = stdev(all_amounts) if len(all_amounts) >= 2 else avg_txn
        else:
            std_txn = avg_txn
        threshold = avg_txn + 2 * std_txn

        for r in this_week_rows:
            if r["amount"] >= threshold and r["amount"] >= 50:
                anomalies.append({
                    "type": "large_transaction",
                    "severity": "medium",
                    "amount": r["amount"],
                    "category": r["category"],
                    "description": r["description"] or "",
                    "date": r["created_at"],
                    "message": (
                        f"Large transaction: ${r['amount']:.2f} on {r['category']}"
                        + (f" ({r['description']})" if r["description"] else "")
                        + f" — this is well above your average of ${avg_txn:.2f}."
                    ),
                })

    # Week-over-week comparison
    this_week_total = sum(r["amount"] for r in this_week_rows)
    last_week_total = sum(r["amount"] for r in last_week_rows)
    if last_week_total > 0:
        wow_change = ((this_week_total - last_week_total) / last_week_total) * 100
    else:
        wow_change = 100.0 if this_week_total > 0 else 0.0

    anomalies.sort(key=lambda a: {"high": 0, "medium": 1, "low": 2}.get(a.get("severity", "low"), 3))

    logger.info("analyze_spending_patterns: %d anomalies, %d insights", len(anomalies), len(insights))
    return {
        "anomalies": anomalies,
        "insights": insights,
        "week_over_week": {
            "this_week": round(this_week_total, 2),
            "last_week": round(last_week_total, 2),
            "change_percent": round(wow_change, 1),
            "direction": "up" if wow_change > 0 else "down" if wow_change < 0 else "flat",
        },
        "message": (
            f"Found {len(anomalies)} unusual pattern(s) this week."
            if anomalies
            else "Your spending patterns look normal this week. No anomalies detected."
        ),
    }


def query_expenses_by_date(
    start_date: str,
    end_date: str,
    category: str = "",
    group_by: str = "none",
) -> dict:
    """Query expenses within a specific date range, optionally filtered by category.

    Accepts ISO dates (YYYY-MM-DD or YYYY-MM-DD HH:MM:SS).
    group_by can be: 'none' (list all), 'day', 'category', 'day_and_category'.
    """
    # Parse and validate dates
    try:
        start_dt = datetime.fromisoformat(start_date)
    except (ValueError, TypeError):
        return {"error": f"Invalid start_date format: {start_date}. Use YYYY-MM-DD."}
    try:
        end_dt = datetime.fromisoformat(end_date)
    except (ValueError, TypeError):
        return {"error": f"Invalid end_date format: {end_date}. Use YYYY-MM-DD."}

    # Make end_date inclusive (end of day)
    if end_dt.hour == 0 and end_dt.minute == 0 and end_dt.second == 0:
        end_dt = end_dt.replace(hour=23, minute=59, second=59)

    start_iso = start_dt.isoformat()
    end_iso = end_dt.isoformat()

    with get_db() as conn:
        if category and category.strip():
            cat = _validate_category(category)
            rows = conn.execute(
                "SELECT id, amount, category, description, created_at "
                "FROM expenses WHERE created_at >= ? AND created_at <= ? "
                "AND category = ? ORDER BY created_at DESC",
                (start_iso, end_iso, cat),
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT id, amount, category, description, created_at "
                "FROM expenses WHERE created_at >= ? AND created_at <= ? "
                "ORDER BY created_at DESC",
                (start_iso, end_iso),
            ).fetchall()

    expenses = [dict(r) for r in rows]
    total = sum(e["amount"] for e in expenses)

    result = {
        "start_date": start_date,
        "end_date": end_date,
        "total_expenses": len(expenses),
        "total_amount": round(total, 2),
    }

    if category:
        result["category_filter"] = category

    # Grouping
    if group_by == "day":
        by_day: dict[str, float] = defaultdict(float)
        for e in expenses:
            day_str = e["created_at"][:10]
            by_day[day_str] += e["amount"]
        result["by_day"] = {k: round(v, 2) for k, v in sorted(by_day.items())}
    elif group_by == "category":
        by_cat: dict[str, dict] = defaultdict(lambda: {"total": 0.0, "count": 0})
        for e in expenses:
            by_cat[e["category"]]["total"] += e["amount"]
            by_cat[e["category"]]["count"] += 1
        result["by_category"] = {
            k: {"total": round(v["total"], 2), "count": v["count"]}
            for k, v in sorted(by_cat.items(), key=lambda x: x[1]["total"], reverse=True)
        }
    elif group_by == "day_and_category":
        grouped: dict[str, dict[str, float]] = defaultdict(lambda: defaultdict(float))
        for e in expenses:
            day_str = e["created_at"][:10]
            grouped[day_str][e["category"]] += e["amount"]
        result["by_day_and_category"] = {
            day: {cat: round(amt, 2) for cat, amt in cats.items()}
            for day, cats in sorted(grouped.items())
        }
    else:
        # Return individual expenses (capped at 50 for readability)
        result["expenses"] = expenses[:50]
        if len(expenses) > 50:
            result["note"] = f"Showing 50 of {len(expenses)} expenses. Use grouping for a summary."

    logger.info(
        "query_expenses_by_date: %s to %s → %d expenses, $%.2f",
        start_date, end_date, len(expenses), total,
    )
    return result


def get_weekly_report() -> dict:
    """Generate a comprehensive weekly spending report.

    Includes: spending breakdown, daily averages, budget status, anomalies,
    comparison to prior week, and actionable recommendations.
    """
    now = datetime.utcnow()
    this_week_start = now - timedelta(days=7)
    last_week_start = now - timedelta(days=14)

    with get_db() as conn:
        # This week
        tw_rows = conn.execute(
            "SELECT amount, category, description, created_at "
            "FROM expenses WHERE created_at >= ? ORDER BY created_at",
            (this_week_start.isoformat(),),
        ).fetchall()

        # Last week
        lw_rows = conn.execute(
            "SELECT amount, category, description, created_at "
            "FROM expenses WHERE created_at >= ? AND created_at < ?",
            (last_week_start.isoformat(), this_week_start.isoformat()),
        ).fetchall()

        # Budget limits
        limits = conn.execute("SELECT * FROM budget_limits").fetchall()

        # Month-to-date spending
        mtd_start = now.replace(day=1).isoformat()
        mtd_row = conn.execute(
            "SELECT COALESCE(SUM(amount), 0) AS spent FROM expenses WHERE created_at >= ?",
            (mtd_start,),
        ).fetchone()

        # Savings goals
        goals = conn.execute("SELECT * FROM savings_goals").fetchall()

    limit_map = {r["category"]: r["monthly_limit"] for r in limits}

    # --- This week breakdown ---
    tw_total = sum(r["amount"] for r in tw_rows)
    tw_count = len(tw_rows)
    tw_by_cat: dict[str, dict] = defaultdict(lambda: {"total": 0.0, "count": 0, "items": []})
    tw_by_day: dict[str, float] = defaultdict(float)

    for r in tw_rows:
        tw_by_cat[r["category"]]["total"] += r["amount"]
        tw_by_cat[r["category"]]["count"] += 1
        tw_by_cat[r["category"]]["items"].append(r["description"] or "")
        try:
            dt = datetime.fromisoformat(r["created_at"].replace("Z", ""))
            tw_by_day[dt.strftime("%A")] += r["amount"]
        except (ValueError, TypeError):
            pass

    top_categories = sorted(
        [
            {"category": cat, "total": round(d["total"], 2), "count": d["count"]}
            for cat, d in tw_by_cat.items()
        ],
        key=lambda x: x["total"],
        reverse=True,
    )

    # --- Last week comparison ---
    lw_total = sum(r["amount"] for r in lw_rows)
    if lw_total > 0:
        wow_change = round(((tw_total - lw_total) / lw_total) * 100, 1)
    else:
        wow_change = 100.0 if tw_total > 0 else 0.0

    # --- Budget status for all categories ---
    budget_status = []
    since = now.replace(day=1).isoformat()
    for cat, limit in limit_map.items():
        spent = 0
        with get_db() as conn:
            row = conn.execute(
                "SELECT COALESCE(SUM(amount), 0) AS spent FROM expenses "
                "WHERE category = ? AND created_at >= ?",
                (cat, since),
            ).fetchone()
            spent = row["spent"]
        pct = (spent / limit * 100) if limit > 0 else 0
        remaining = limit - spent
        if pct >= 100:
            status = "🚨 OVER"
        elif pct >= 85:
            status = "🔴 Critical"
        elif pct >= 70:
            status = "🟡 Warning"
        else:
            status = "✅ On Track"
        budget_status.append({
            "category": cat,
            "spent": round(spent, 2),
            "limit": round(limit, 2),
            "percent": round(pct, 1),
            "remaining": round(remaining, 2),
            "status": status,
        })

    budget_status.sort(key=lambda b: b["percent"], reverse=True)

    # --- Unusual spending detection ---
    unusual = []
    lw_by_cat: dict[str, float] = defaultdict(float)
    for r in lw_rows:
        lw_by_cat[r["category"]] += r["amount"]

    for cat, tw_cat_total in {c: d["total"] for c, d in tw_by_cat.items()}.items():
        lw_cat = lw_by_cat.get(cat, 0)
        if lw_cat > 0 and tw_cat_total / lw_cat >= 2.0:
            unusual.append(
                f"{cat}: ${tw_cat_total:.2f} this week vs ${lw_cat:.2f} last week "
                f"({tw_cat_total / lw_cat:.1f}x increase)"
            )
        elif lw_cat == 0 and tw_cat_total > 20:
            unusual.append(f"{cat}: ${tw_cat_total:.2f} this week (new category!)")

    # --- Biggest single expense ---
    biggest = None
    if tw_rows:
        max_exp = max(tw_rows, key=lambda r: r["amount"])
        biggest = {
            "amount": max_exp["amount"],
            "category": max_exp["category"],
            "description": max_exp["description"] or "",
            "date": max_exp["created_at"],
        }

    # --- Daily average ---
    daily_avg = round(tw_total / 7, 2)

    # --- Quick recommendations ---
    recommendations = []
    if wow_change > 30:
        recommendations.append(
            f"Spending is up {wow_change:.0f}% vs last week. Review your top categories."
        )
    for b in budget_status:
        if b["percent"] >= 85:
            recommendations.append(
                f"Your {b['category']} budget is at {b['percent']:.0f}%. "
                f"Only ${b['remaining']:.2f} left — slow down spending here."
            )
    if not recommendations:
        recommendations.append("Great week! Your spending is under control. Keep it up! 🎉")

    report = {
        "report_period": f"{this_week_start.strftime('%b %d')} – {now.strftime('%b %d, %Y')}",
        "summary": {
            "total_spent": round(tw_total, 2),
            "transaction_count": tw_count,
            "daily_average": daily_avg,
        },
        "top_categories": top_categories[:5],
        "spending_by_day": {k: round(v, 2) for k, v in tw_by_day.items()},
        "week_comparison": {
            "this_week": round(tw_total, 2),
            "last_week": round(lw_total, 2),
            "change_percent": wow_change,
            "direction": "up" if wow_change > 0 else "down" if wow_change < 0 else "flat",
        },
        "budget_status": budget_status,
        "unusual_spending": unusual,
        "biggest_expense": biggest,
        "month_to_date": round(mtd_row["spent"], 2),
        "recommendations": recommendations,
    }

    logger.info("get_weekly_report: $%.2f spent, %d transactions", tw_total, tw_count)
    return report


def suggest_savings_goals() -> dict:
    """Analyse spending patterns and suggest realistic, personalised savings goals.

    Looks at discretionary vs essential spending, identifies areas to cut back,
    and suggests specific dollar amounts the user could realistically save.
    """
    now = datetime.utcnow()
    # Use last 60 days of data for reliable averages
    since = (now - timedelta(days=60)).isoformat()

    DISCRETIONARY = {"dining", "entertainment", "shopping", "subscriptions", "coffee", "hobbies"}
    ESSENTIAL = {"groceries", "rent", "utilities", "transport", "insurance", "healthcare", "gas"}

    # Check for saved monthly salary
    salary_str = _get_profile_value("monthly_salary")
    monthly_salary = None
    if salary_str:
        try:
            monthly_salary = float(salary_str.replace("$", "").replace(",", ""))
        except ValueError:
            monthly_salary = None

    with get_db() as conn:
        rows = conn.execute(
            "SELECT category, SUM(amount) AS total, COUNT(*) AS count "
            "FROM expenses WHERE created_at >= ? GROUP BY category",
            (since,),
        ).fetchall()

        limits = conn.execute("SELECT * FROM budget_limits").fetchall()
        goals = conn.execute("SELECT * FROM savings_goals").fetchall()

    limit_map = {r["category"]: r["monthly_limit"] for r in limits}
    cat_data = {r["category"]: {"total": r["total"], "count": r["count"]} for r in rows}

    # Approximate to monthly (60 days → divide by 2)
    monthly_data = {cat: {"monthly": round(d["total"] / 2, 2), "count": d["count"]}
                    for cat, d in cat_data.items()}

    total_monthly = sum(d["monthly"] for d in monthly_data.values())
    discretionary_monthly = sum(
        d["monthly"] for cat, d in monthly_data.items() if cat in DISCRETIONARY
    )
    essential_monthly = sum(
        d["monthly"] for cat, d in monthly_data.items() if cat in ESSENTIAL
    )
    other_monthly = total_monthly - discretionary_monthly - essential_monthly

    suggestions = []

    # 1. Suggest cutting discretionary categories by 15-25%
    for cat, data in monthly_data.items():
        if cat in DISCRETIONARY and data["monthly"] > 20:
            cut_pct = 20
            save_amount = round(data["monthly"] * cut_pct / 100, 2)
            suggestions.append({
                "type": "reduce_spending",
                "category": cat,
                "current_monthly": data["monthly"],
                "suggested_saving": save_amount,
                "cut_percentage": cut_pct,
                "message": (
                    f"By reducing {cat} spending by {cut_pct}% "
                    f"(${data['monthly']:.2f} → ${data['monthly'] - save_amount:.2f}/mo), "
                    f"you could save ${save_amount:.2f}/month (${save_amount * 12:.2f}/year)."
                ),
            })

    # 2. Check categories over budget — savings by just hitting budget
    for cat, limit in limit_map.items():
        if cat in monthly_data:
            monthly_spend = monthly_data[cat]["monthly"]
            if monthly_spend > limit:
                overage = round(monthly_spend - limit, 2)
                suggestions.append({
                    "type": "stick_to_budget",
                    "category": cat,
                    "current_monthly": monthly_spend,
                    "budget_limit": limit,
                    "suggested_saving": overage,
                    "message": (
                        f"Just by sticking to your ${limit:.2f}/mo {cat} budget, "
                        f"you'd save ${overage:.2f}/month (${overage * 12:.2f}/year). "
                        f"You're currently spending ${monthly_spend:.2f}/mo."
                    ),
                })

    # 3. Suggest overall savings rate target (use salary if known, else expenses)
    base_amount = monthly_salary if monthly_salary else total_monthly
    base_label = "salary" if monthly_salary else "spending"
    if base_amount > 0:
        for target_pct in [10, 15, 20]:
            save_target = round(base_amount * target_pct / 100, 2)
            suggestions.append({
                "type": "savings_rate",
                "target_percentage": target_pct,
                "monthly_savings": save_target,
                "annual_savings": round(save_target * 12, 2),
                "message": (
                    f"A {target_pct}% savings rate on your ${base_amount:.2f}/mo {base_label} "
                    f"= ${save_target:.2f}/month saved (${save_target * 12:.2f}/year)."
                ),
            })

    # 4. Suggest specific goals based on total potential savings
    total_potential = sum(s["suggested_saving"] for s in suggestions if "suggested_saving" in s)
    goal_ideas = []
    if total_potential >= 50:
        goal_ideas.append({
            "name": "Emergency Fund",
            "target": round(total_monthly * 3, 2),
            "monthly_contribution": round(total_potential * 0.5, 2),
            "message": (
                f"Start an emergency fund of ${total_monthly * 3:.2f} "
                f"(3 months expenses). Save ${total_potential * 0.5:.2f}/mo "
                f"and you'll hit it in ~{round(total_monthly * 3 / (total_potential * 0.5)):.0f} months."
            ),
        })
    if total_potential >= 100:
        goal_ideas.append({
            "name": "Vacation Fund",
            "target": 2000,
            "monthly_contribution": round(total_potential * 0.3, 2),
            "message": (
                f"Save ${total_potential * 0.3:.2f}/mo for a $2,000 vacation fund. "
                f"You'd reach it in ~{round(2000 / (total_potential * 0.3)):.0f} months."
            ),
        })

    suggestions.sort(key=lambda s: s.get("suggested_saving", 0), reverse=True)

    logger.info("suggest_savings_goals: %d suggestions, $%.2f potential/mo",
                len(suggestions), total_potential)
    result = {
        "spending_overview": {
            "total_monthly": round(total_monthly, 2),
            "discretionary": round(discretionary_monthly, 2),
            "essential": round(essential_monthly, 2),
            "other": round(other_monthly, 2),
        },
        "suggestions": suggestions[:8],
        "goal_ideas": goal_ideas,
        "total_potential_savings": round(total_potential, 2),
        "message": (
            f"Based on your spending of ${total_monthly:.2f}/mo, "
            f"you could potentially save ${total_potential:.2f}/month "
            f"with a few adjustments."
            if total_potential > 0
            else "Keep tracking expenses so I can suggest personalised savings goals!"
        ),
    }

    if monthly_salary:
        surplus = round(monthly_salary - total_monthly, 2)
        result["salary_context"] = {
            "monthly_salary": monthly_salary,
            "monthly_surplus": surplus,
            "expense_to_income_ratio": round((total_monthly / monthly_salary) * 100, 1),
        }
    else:
        result["salary_note"] = (
            "Tip: Tell me your monthly salary for more personalised suggestions "
            "(e.g. 'my salary is $3500')."
        )

    return result


def investigate_overspending(category: str = "") -> dict:
    """Deep-dive into WHY the user overspent: day-of-week patterns, biggest
    transactions, month-over-month change, and week-by-week breakdown."""
    now = datetime.utcnow()
    this_month_start = now.replace(day=1)
    first_of_this = this_month_start
    last_month_end = first_of_this - timedelta(days=1)
    last_month_start = last_month_end.replace(day=1)

    cat_filter = ""
    params_this: list = [this_month_start.isoformat()]
    params_last: list = [last_month_start.isoformat(), first_of_this.isoformat()]

    if category and category.strip():
        category = _validate_category(category)
        cat_filter = " AND category = ?"
        params_this.append(category)
        params_last.append(category)

    with get_db() as conn:
        # All expenses this month (optionally filtered)
        this_rows = conn.execute(
            "SELECT amount, category, description, created_at "
            f"FROM expenses WHERE created_at >= ?{cat_filter} "
            "ORDER BY created_at",
            params_this,
        ).fetchall()

        # All expenses last month (same filter)
        last_rows = conn.execute(
            "SELECT amount, category, description, created_at "
            f"FROM expenses WHERE created_at >= ? AND created_at < ?{cat_filter} "
            "ORDER BY created_at",
            params_last,
        ).fetchall()

    if not this_rows:
        return {
            "message": (
                f"No expenses found this month"
                + (f" for '{category}'" if category else "")
                + ". Nothing to investigate yet!"
            )
        }

    this_total = sum(r["amount"] for r in this_rows)
    last_total = sum(r["amount"] for r in last_rows)

    # ── 1. Spending by day of week ──
    by_dow: dict[str, dict] = {}
    dow_order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
    for d in dow_order:
        by_dow[d] = {"total": 0.0, "count": 0}

    for r in this_rows:
        try:
            dt = datetime.fromisoformat(r["created_at"].replace("Z", ""))
            day_name = dt.strftime("%A")
            by_dow[day_name]["total"] += r["amount"]
            by_dow[day_name]["count"] += 1
        except (ValueError, TypeError):
            pass

    day_of_week_ranking = sorted(
        [
            {"day": d, "total": round(info["total"], 2), "transactions": info["count"]}
            for d, info in by_dow.items()
            if info["count"] > 0
        ],
        key=lambda x: x["total"],
        reverse=True,
    )

    worst_day = day_of_week_ranking[0] if day_of_week_ranking else None

    # ── 2. Top 3 biggest single transactions (the culprits) ──
    sorted_by_amount = sorted(this_rows, key=lambda r: r["amount"], reverse=True)
    top_culprits = []
    for r in sorted_by_amount[:3]:
        top_culprits.append({
            "amount": r["amount"],
            "category": r["category"],
            "description": r["description"] or "(no description)",
            "date": r["created_at"][:10],
        })

    culprit_total = sum(c["amount"] for c in top_culprits)
    culprit_pct = round((culprit_total / this_total * 100), 1) if this_total > 0 else 0

    # ── 3. Month-over-month comparison ──
    if last_total > 0:
        mom_change_pct = round((this_total - last_total) / last_total * 100, 1)
    else:
        mom_change_pct = 100.0 if this_total > 0 else 0.0

    # Per-category change
    this_by_cat: dict[str, float] = defaultdict(float)
    last_by_cat: dict[str, float] = defaultdict(float)
    for r in this_rows:
        this_by_cat[r["category"]] += r["amount"]
    for r in last_rows:
        last_by_cat[r["category"]] += r["amount"]

    category_changes = []
    for cat in sorted(set(list(this_by_cat.keys()) + list(last_by_cat.keys()))):
        curr = this_by_cat.get(cat, 0)
        prev = last_by_cat.get(cat, 0)
        if prev > 0:
            pct = round((curr - prev) / prev * 100, 1)
        else:
            pct = 100.0 if curr > 0 else 0.0
        category_changes.append({
            "category": cat,
            "this_month": round(curr, 2),
            "last_month": round(prev, 2),
            "change_pct": pct,
            "difference": round(curr - prev, 2),
        })
    category_changes.sort(key=lambda c: c["difference"], reverse=True)

    # ── 4. Week-by-week breakdown ──
    weeks: dict[str, dict[str, float]] = defaultdict(lambda: defaultdict(float))
    week_totals: dict[str, float] = defaultdict(float)

    for r in this_rows:
        try:
            dt = datetime.fromisoformat(r["created_at"].replace("Z", ""))
            # Week number within the month (1-based)
            week_num = (dt.day - 1) // 7 + 1
            week_label = f"Week {week_num} ({this_month_start.strftime('%b')} {(week_num-1)*7+1}-{min(week_num*7, 28)})"
            weeks[week_label][r["category"]] += r["amount"]
            week_totals[week_label] += r["amount"]
        except (ValueError, TypeError):
            pass

    week_breakdown = []
    for wk in sorted(weeks.keys()):
        cats_in_week = {c: round(v, 2) for c, v in sorted(weeks[wk].items(), key=lambda x: x[1], reverse=True)}
        week_breakdown.append({
            "week": wk,
            "total": round(week_totals[wk], 2),
            "categories": cats_in_week,
        })

    # ── Build verdict ──
    verdict_parts = []
    if mom_change_pct > 0:
        verdict_parts.append(
            f"Spending is up {mom_change_pct}% vs last month "
            f"(${this_total:.2f} vs ${last_total:.2f})."
        )
    if top_culprits:
        verdict_parts.append(
            f"Your top {len(top_culprits)} transactions alone account for "
            f"${culprit_total:.2f} ({culprit_pct}% of total)."
        )
    if worst_day:
        verdict_parts.append(
            f"{worst_day['day']}s are your most expensive day "
            f"(${worst_day['total']:.2f} across {worst_day['transactions']} transactions)."
        )
    if category_changes and category_changes[0]["difference"] > 0:
        top_cat = category_changes[0]
        verdict_parts.append(
            f"Biggest increase: {top_cat['category']} is up ${top_cat['difference']:.2f} "
            f"(+{top_cat['change_pct']}%) vs last month."
        )

    logger.info("investigate_overspending: $%.2f this month, %d transactions", this_total, len(this_rows))

    return {
        "verdict": " ".join(verdict_parts),
        "this_month_total": round(this_total, 2),
        "last_month_total": round(last_total, 2),
        "month_change_pct": mom_change_pct,
        "category_filter": category or "all",
        "day_of_week_ranking": day_of_week_ranking,
        "top_culprits": top_culprits,
        "culprit_share_pct": culprit_pct,
        "category_changes": category_changes[:6],
        "week_breakdown": week_breakdown,
    }


def spending_personality() -> dict:
    """Analyse 90 days of expenses to determine WHEN the user spends most and
    assign a spending personality label."""
    now = datetime.utcnow()
    since = (now - timedelta(days=90)).isoformat()

    DISCRETIONARY = {
        "dining", "entertainment", "shopping", "subscriptions",
        "coffee", "hobbies", "gifts",
    }

    with get_db() as conn:
        rows = conn.execute(
            "SELECT amount, category, created_at FROM expenses "
            "WHERE created_at >= ? ORDER BY created_at",
            (since,),
        ).fetchall()

    if len(rows) < 3:
        return {
            "message": "Not enough data yet (need at least a few weeks). Keep logging!",
            "personality": None,
        }

    total = sum(r["amount"] for r in rows)

    # ── Weekend vs weekday ──
    weekend_total = 0.0
    weekday_total = 0.0
    by_dow: dict[str, dict] = {}
    dow_order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
    for d in dow_order:
        by_dow[d] = {"total": 0.0, "count": 0}

    for r in rows:
        try:
            dt = datetime.fromisoformat(r["created_at"].replace("Z", ""))
            day_name = dt.strftime("%A")
            by_dow[day_name]["total"] += r["amount"]
            by_dow[day_name]["count"] += 1
            if dt.weekday() >= 5:  # Saturday=5, Sunday=6
                weekend_total += r["amount"]
            else:
                weekday_total += r["amount"]
        except (ValueError, TypeError):
            pass

    weekend_pct = round((weekend_total / total * 100), 1) if total > 0 else 0
    weekday_pct = round(100 - weekend_pct, 1)

    # Busiest day of the week
    busiest_day = max(
        [{"day": d, "total": round(info["total"], 2), "count": info["count"]}
         for d, info in by_dow.items() if info["count"] > 0],
        key=lambda x: x["total"],
        default={"day": "N/A", "total": 0, "count": 0},
    )

    # Day-by-day breakdown for display
    day_breakdown = [
        {
            "day": d,
            "total": round(by_dow[d]["total"], 2),
            "transactions": by_dow[d]["count"],
            "pct": round((by_dow[d]["total"] / total * 100), 1) if total > 0 else 0,
        }
        for d in dow_order
        if by_dow[d]["count"] > 0
    ]

    # ── Week-of-month analysis ──
    week_buckets = {
        "Week 1 (1st-7th)": {"total": 0.0, "count": 0},
        "Week 2 (8th-14th)": {"total": 0.0, "count": 0},
        "Week 3 (15th-21st)": {"total": 0.0, "count": 0},
        "Week 4 (22nd+)": {"total": 0.0, "count": 0},
    }
    bucket_keys = list(week_buckets.keys())

    for r in rows:
        try:
            dt = datetime.fromisoformat(r["created_at"].replace("Z", ""))
            day = dt.day
            if day <= 7:
                key = bucket_keys[0]
            elif day <= 14:
                key = bucket_keys[1]
            elif day <= 21:
                key = bucket_keys[2]
            else:
                key = bucket_keys[3]
            week_buckets[key]["total"] += r["amount"]
            week_buckets[key]["count"] += 1
        except (ValueError, TypeError):
            pass

    week_of_month = [
        {
            "period": k,
            "total": round(v["total"], 2),
            "transactions": v["count"],
            "pct": round((v["total"] / total * 100), 1) if total > 0 else 0,
        }
        for k, v in week_buckets.items()
        if v["count"] > 0
    ]

    busiest_week = max(week_of_month, key=lambda w: w["total"], default=None)

    # ── Discretionary vs essential ──
    discretionary_total = sum(r["amount"] for r in rows if r["category"] in DISCRETIONARY)
    essential_total = total - discretionary_total
    discretionary_pct = round((discretionary_total / total * 100), 1) if total > 0 else 0

    # ── Assign personality ──
    personality = "Steady Spender"
    personality_emoji = ""
    personality_desc = ""

    if weekend_pct > 60:
        personality = "Weekend Splurger"
        personality_emoji = "🎉"
        personality_desc = (
            f"You spend {weekend_pct}% of your money on weekends! "
            f"Saturdays and Sundays are where your wallet takes the biggest hit."
        )
    elif busiest_week and "1st-7th" in busiest_week["period"] and busiest_week["pct"] > 35:
        personality = "Fresh Paycheck Spender"
        personality_emoji = "💸"
        personality_desc = (
            f"You spend the most in the first week of the month ({busiest_week['pct']}%). "
            f"Classic pattern -- the money feels fresh and available!"
        )
    elif busiest_week and "22nd" in busiest_week["period"] and busiest_week["pct"] > 30:
        personality = "Month-End Rusher"
        personality_emoji = "🏃"
        personality_desc = (
            f"You spend the most in the last week ({busiest_week['pct']}%). "
            f"Either month-end bills or a rush to use what's left!"
        )
    elif discretionary_pct > 60:
        personality = "Lifestyle Spender"
        personality_emoji = "✨"
        personality_desc = (
            f"{discretionary_pct}% of your spending is on wants (dining, shopping, entertainment). "
            f"You enjoy the finer things -- just make sure it fits the budget!"
        )
    else:
        personality_emoji = "⚖️"
        personality_desc = (
            "Your spending is well-distributed across the week and month. "
            "No extreme patterns -- you're a balanced, consistent spender."
        )

    # ── Time-of-month insight ──
    time_insight = ""
    if busiest_week:
        time_insight = (
            f"You spend the most during {busiest_week['period']} "
            f"(${busiest_week['total']:.2f}, {busiest_week['pct']}% of total)."
        )

    logger.info(
        "spending_personality: %s (%s) -- %.0f%% weekend, %.0f%% discretionary",
        personality, personality_emoji, weekend_pct, discretionary_pct,
    )

    return {
        "personality": personality,
        "emoji": personality_emoji,
        "description": personality_desc,
        "analysis_period_days": 90,
        "total_analyzed": round(total, 2),
        "transactions_analyzed": len(rows),
        "weekend_vs_weekday": {
            "weekend_pct": weekend_pct,
            "weekday_pct": weekday_pct,
            "weekend_total": round(weekend_total, 2),
            "weekday_total": round(weekday_total, 2),
        },
        "busiest_day": busiest_day,
        "day_breakdown": day_breakdown,
        "week_of_month": week_of_month,
        "busiest_week": busiest_week,
        "time_insight": time_insight,
        "discretionary_vs_essential": {
            "discretionary_pct": discretionary_pct,
            "essential_pct": round(100 - discretionary_pct, 1),
            "discretionary_total": round(discretionary_total, 2),
            "essential_total": round(essential_total, 2),
        },
    }


def what_if_scenario(
    action: str,
    category: str = "",
    reduce_by: float = 0,
    goal_amount: float = 0,
    goal_name: str = "",
) -> dict:
    """Run a hypothetical financial scenario using the user's real spending data
    as a 2-month baseline.

    Actions:
      cut_category  - "What if I cut <category> by $X/month?"
      save_monthly  - "What if I save $X/month?"
      reach_goal    - "How much/month to reach $X in N months?"
    """
    action = str(action).lower().strip()
    if action not in ("cut_category", "save_monthly", "reach_goal"):
        return {"error": f"Unknown action '{action}'. Use cut_category, save_monthly, or reach_goal."}

    now = datetime.utcnow()
    since = (now - timedelta(days=60)).isoformat()

    with get_db() as conn:
        cat_rows = conn.execute(
            "SELECT category, SUM(amount) AS total FROM expenses "
            "WHERE created_at >= ? GROUP BY category ORDER BY total DESC",
            (since,),
        ).fetchall()
        goals = conn.execute("SELECT * FROM savings_goals").fetchall()

    # Monthly averages (60 days -> /2)
    monthly_by_cat = {r["category"]: round(r["total"] / 2, 2) for r in cat_rows}
    total_monthly = sum(monthly_by_cat.values())

    # ── ACTION 1: cut_category ──
    if action == "cut_category":
        if not category:
            return {"error": "Please specify which category to cut (e.g. 'dining')."}
        category = _validate_category(category)
        reduce_by = float(reduce_by) if reduce_by else 0

        current = monthly_by_cat.get(category, 0)
        if current <= 0:
            return {"error": f"No spending data for '{category}' in the last 60 days."}
        if reduce_by <= 0:
            return {"error": "Please specify how much to reduce by (reduce_by > 0)."}
        if reduce_by > current:
            reduce_by = current  # can't cut more than you spend

        new_monthly = round(current - reduce_by, 2)
        annual_savings = round(reduce_by * 12, 2)

        result = {
            "action": "cut_category",
            "category": category,
            "current_monthly": current,
            "reduce_by": round(reduce_by, 2),
            "new_monthly": new_monthly,
            "monthly_savings": round(reduce_by, 2),
            "annual_savings": annual_savings,
            "cut_percentage": round((reduce_by / current) * 100, 1),
        }

        if goal_amount and goal_amount > 0:
            months_needed = goal_amount / reduce_by
            target_date = now + timedelta(days=months_needed * 30.44)
            result["goal_amount"] = round(goal_amount, 2)
            result["months_to_goal"] = round(months_needed, 1)
            result["target_date"] = target_date.strftime("%B %Y")
            result["message"] = (
                f"By cutting {category} from ${current:.2f} to ${new_monthly:.2f}/mo "
                f"(saving ${reduce_by:.2f}/mo), you'd reach ${goal_amount:,.2f} "
                f"in ~{months_needed:.0f} months ({target_date.strftime('%B %Y')}). "
                f"That's ${annual_savings:,.2f}/year saved!"
            )
        else:
            result["message"] = (
                f"Cutting {category} by ${reduce_by:.2f}/mo "
                f"(${current:.2f} -> ${new_monthly:.2f}) saves "
                f"${reduce_by:.2f}/month and ${annual_savings:,.2f}/year."
            )

        logger.info("what_if cut_category: %s -%s/mo", category, reduce_by)
        return result

    # ── ACTION 2: save_monthly ──
    if action == "save_monthly":
        monthly_save = float(reduce_by) if reduce_by else 0
        if monthly_save <= 0:
            return {"error": "Please specify how much to save per month (reduce_by > 0)."}

        feasibility_pct = round((monthly_save / total_monthly) * 100, 1) if total_monthly > 0 else 0
        if feasibility_pct <= 15:
            feasibility = "Very achievable"
        elif feasibility_pct <= 30:
            feasibility = "Achievable with discipline"
        elif feasibility_pct <= 50:
            feasibility = "Challenging but possible"
        else:
            feasibility = "Very aggressive -- review your budget"

        # Timeline for each existing savings goal
        goal_timelines = []
        for g in goals:
            remaining = g["target_amount"] - g["current_amount"]
            if remaining > 0:
                months = remaining / monthly_save
                target_date = now + timedelta(days=months * 30.44)
                goal_timelines.append({
                    "name": g["name"],
                    "target": round(g["target_amount"], 2),
                    "saved_so_far": round(g["current_amount"], 2),
                    "remaining": round(remaining, 2),
                    "months_needed": round(months, 1),
                    "target_date": target_date.strftime("%B %Y"),
                })

        # If a custom goal_amount was given, add that too
        if goal_amount and goal_amount > 0:
            months = goal_amount / monthly_save
            target_date = now + timedelta(days=months * 30.44)
            goal_timelines.append({
                "name": goal_name or "Custom Goal",
                "target": round(goal_amount, 2),
                "saved_so_far": 0,
                "remaining": round(goal_amount, 2),
                "months_needed": round(months, 1),
                "target_date": target_date.strftime("%B %Y"),
            })

        # Milestones
        milestones = []
        for amt in [500, 1000, 2500, 5000, 10000]:
            m = amt / monthly_save
            if m <= 120:  # only show if reachable within 10 years
                dt = now + timedelta(days=m * 30.44)
                milestones.append({
                    "amount": amt,
                    "months": round(m, 1),
                    "date": dt.strftime("%B %Y"),
                })

        result = {
            "action": "save_monthly",
            "monthly_savings": round(monthly_save, 2),
            "annual_savings": round(monthly_save * 12, 2),
            "pct_of_spending": feasibility_pct,
            "feasibility": feasibility,
            "total_monthly_spending": round(total_monthly, 2),
            "goal_timelines": goal_timelines,
            "milestones": milestones,
            "message": (
                f"Saving ${monthly_save:.2f}/mo (${monthly_save * 12:,.2f}/yr) "
                f"= {feasibility_pct}% of your spending. {feasibility}."
            ),
        }

        logger.info("what_if save_monthly: $%.2f/mo (%.1f%% of spend)", monthly_save, feasibility_pct)
        return result

    # ── ACTION 3: reach_goal ──
    if action == "reach_goal":
        if not goal_amount or goal_amount <= 0:
            return {"error": "Please specify a goal amount (goal_amount > 0)."}

        timelines = []
        for months in [6, 12, 18, 24]:
            per_month = goal_amount / months
            pct_of_spend = round((per_month / total_monthly) * 100, 1) if total_monthly > 0 else 0
            target_date = now + timedelta(days=months * 30.44)

            if pct_of_spend <= 10:
                rating = "Easy"
            elif pct_of_spend <= 20:
                rating = "Moderate"
            elif pct_of_spend <= 35:
                rating = "Challenging"
            elif pct_of_spend <= 50:
                rating = "Hard"
            else:
                rating = "Unrealistic"

            timelines.append({
                "months": months,
                "monthly_amount": round(per_month, 2),
                "pct_of_spending": pct_of_spend,
                "feasibility": rating,
                "target_date": target_date.strftime("%B %Y"),
            })

        # Find the sweet spot (first "Moderate" or "Easy")
        recommended = None
        for t in timelines:
            if t["feasibility"] in ("Easy", "Moderate"):
                recommended = t
                break
        if not recommended:
            recommended = timelines[-1]  # longest timeline as fallback

        result = {
            "action": "reach_goal",
            "goal_amount": round(goal_amount, 2),
            "goal_name": goal_name or "Savings Goal",
            "total_monthly_spending": round(total_monthly, 2),
            "timelines": timelines,
            "recommended": recommended,
            "message": (
                f"To save ${goal_amount:,.2f}, I'd recommend the "
                f"{recommended['months']}-month plan: ${recommended['monthly_amount']:.2f}/mo "
                f"({recommended['pct_of_spending']}% of spending -- {recommended['feasibility']}). "
                f"You'd reach it by {recommended['target_date']}."
            ),
        }

        logger.info("what_if reach_goal: $%.2f goal, recommended %d months", goal_amount, recommended["months"])
        return result

    return {"error": "Unknown action."}


def roast_my_spending() -> dict:
    """Analyse the last 30 days and build raw material for a brutally honest,
    funny roast of the user's spending habits."""
    now = datetime.utcnow()
    since = (now - timedelta(days=30)).isoformat()

    DISCRETIONARY = {
        "dining", "entertainment", "shopping", "subscriptions",
        "coffee", "hobbies", "gifts",
    }
    ESSENTIAL = {
        "groceries", "rent", "utilities", "transport", "insurance",
        "healthcare", "gas",
    }

    with get_db() as conn:
        rows = conn.execute(
            "SELECT amount, category, description, created_at "
            "FROM expenses WHERE created_at >= ? ORDER BY amount DESC",
            (since,),
        ).fetchall()
        limits = conn.execute("SELECT * FROM budget_limits").fetchall()

    if len(rows) < 2:
        return {
            "roast_lines": ["You have barely any expenses logged. Either you're a monk or you're hiding something."],
            "guilty_pleasure": None,
            "biggest_splurge": None,
            "spending_score": "? (Insufficient Data to Judge You)",
            "redemption_tip": "Log more expenses so I can properly roast you next time.",
        }

    total = sum(r["amount"] for r in rows)
    limit_map = {r["category"]: r["monthly_limit"] for r in limits}

    # --- Category totals ---
    by_cat: dict[str, dict] = defaultdict(lambda: {"total": 0.0, "count": 0, "items": []})
    for r in rows:
        by_cat[r["category"]]["total"] += r["amount"]
        by_cat[r["category"]]["count"] += 1
        if r["description"]:
            by_cat[r["category"]]["items"].append(r["description"])

    cat_ranked = sorted(by_cat.items(), key=lambda x: x[1]["total"], reverse=True)

    # --- Biggest single splurge ---
    top = rows[0]
    biggest_splurge = {
        "amount": top["amount"],
        "category": top["category"],
        "description": top["description"] or "(no description)",
        "date": top["created_at"][:10],
        "pct_of_total": round((top["amount"] / total) * 100, 1) if total > 0 else 0,
    }

    # --- Guilty pleasure: highest discretionary category ---
    guilty_pleasure = None
    for cat, data in cat_ranked:
        if cat in DISCRETIONARY:
            guilty_pleasure = {
                "category": cat,
                "total": round(data["total"], 2),
                "count": data["count"],
                "pct_of_total": round((data["total"] / total) * 100, 1) if total > 0 else 0,
                "sample_items": data["items"][:3],
            }
            break

    # --- Categories that beat essentials ---
    essential_total = sum(d["total"] for c, d in by_cat.items() if c in ESSENTIAL)
    discretionary_total = sum(d["total"] for c, d in by_cat.items() if c in DISCRETIONARY)
    disc_pct = round((discretionary_total / total) * 100, 1) if total > 0 else 0

    # Find discretionary cats that individually beat essential cats
    beats_essentials = []
    essential_cats = {c: d["total"] for c, d in by_cat.items() if c in ESSENTIAL}
    for cat, data in by_cat.items():
        if cat in DISCRETIONARY:
            for ec, et in essential_cats.items():
                if data["total"] > et and et > 0:
                    beats_essentials.append({
                        "fun_category": cat,
                        "fun_amount": round(data["total"], 2),
                        "essential_category": ec,
                        "essential_amount": round(et, 2),
                    })

    # --- Over-budget categories ---
    over_budget = []
    for cat, limit in limit_map.items():
        spent = by_cat.get(cat, {}).get("total", 0)
        if spent > limit and limit > 0:
            over_pct = round(((spent - limit) / limit) * 100, 1)
            over_budget.append({
                "category": cat,
                "spent": round(spent, 2),
                "limit": round(limit, 2),
                "over_by": round(spent - limit, 2),
                "over_pct": over_pct,
            })
    over_budget.sort(key=lambda x: x["over_pct"], reverse=True)

    # --- Build roast lines (raw material for Claude) ---
    roast_lines = []

    # Biggest splurge
    roast_lines.append(
        f"BIGGEST SPLURGE: ${biggest_splurge['amount']:.2f} on {biggest_splurge['category']} "
        f"({biggest_splurge['description']}) -- that's {biggest_splurge['pct_of_total']}% of "
        f"your entire month in ONE transaction."
    )

    # Guilty pleasure
    if guilty_pleasure:
        roast_lines.append(
            f"GUILTY PLEASURE: You dropped ${guilty_pleasure['total']:.2f} on "
            f"{guilty_pleasure['category']} ({guilty_pleasure['count']} times). "
            f"That's {guilty_pleasure['pct_of_total']}% of your total spending."
        )

    # Discretionary vs essential ratio
    if disc_pct > 50:
        roast_lines.append(
            f"PRIORITIES CHECK: {disc_pct}% of your spending is on wants vs needs. "
            f"${discretionary_total:.2f} on fun stuff vs ${essential_total:.2f} on essentials."
        )

    # Categories beating essentials
    for b in beats_essentials[:2]:
        roast_lines.append(
            f"PRIORITY FAIL: You spent MORE on {b['fun_category']} (${b['fun_amount']:.2f}) "
            f"than on {b['essential_category']} (${b['essential_amount']:.2f})."
        )

    # Over-budget categories
    for ob in over_budget[:2]:
        roast_lines.append(
            f"BUDGET BREACH: {ob['category']} is {ob['over_pct']}% over budget "
            f"(${ob['spent']:.2f} spent vs ${ob['limit']:.2f} limit). "
            f"Over by ${ob['over_by']:.2f}."
        )

    # Transaction frequency
    if len(rows) > 20:
        daily_avg = len(rows) / 30
        roast_lines.append(
            f"FREQUENCY: {len(rows)} transactions in 30 days -- that's "
            f"{daily_avg:.1f} purchases per day. Your card never rests."
        )

    # Ensure at least 3 lines
    if len(roast_lines) < 3:
        top_cat_name, top_cat_data = cat_ranked[0]
        roast_lines.append(
            f"TOP CATEGORY: {top_cat_name} at ${top_cat_data['total']:.2f} "
            f"({round(top_cat_data['total']/total*100, 1)}% of total). "
            f"That's where your money goes to die."
        )

    # --- Spending score ---
    penalty = 0
    if disc_pct > 60:
        penalty += 3
    elif disc_pct > 40:
        penalty += 1
    penalty += len(over_budget) * 2
    if biggest_splurge["pct_of_total"] > 30:
        penalty += 2
    elif biggest_splurge["pct_of_total"] > 15:
        penalty += 1

    score_map = [
        (0, "A", "Suspiciously Responsible"),
        (1, "A-", "Annoyingly Sensible"),
        (2, "B+", "Mostly Adulting"),
        (3, "B", "Could Be Worse"),
        (4, "B-", "Trying But Slipping"),
        (5, "C+", "Questionable Choices"),
        (6, "C", "Financial Freestyle"),
        (7, "C-", "Living Dangerously"),
        (8, "D+", "Budget? What Budget?"),
        (9, "D", "Financially Chaotic"),
    ]
    score_idx = min(penalty, len(score_map) - 1)
    grade, grade_letter, grade_label = score_map[score_idx]
    spending_score = f"{grade_letter} ({grade_label})"

    # --- Redemption tip ---
    if over_budget:
        worst = over_budget[0]
        redemption_tip = (
            f"Seriously though: if you just brought {worst['category']} back to its "
            f"${worst['limit']:.2f} budget, you'd save ${worst['over_by']:.2f}/month "
            f"(${worst['over_by'] * 12:.2f}/year). That's a real vacation."
        )
    elif guilty_pleasure:
        cut_20 = round(guilty_pleasure["total"] * 0.2, 2)
        redemption_tip = (
            f"Real talk: cutting {guilty_pleasure['category']} by just 20% "
            f"saves ${cut_20:.2f}/month (${cut_20 * 12:.2f}/year). "
            f"You'd barely notice, but your wallet would."
        )
    else:
        redemption_tip = (
            f"Honestly, you're not doing terrible. Set budgets for your top 3 "
            f"categories and you'll be ahead of 90% of people."
        )

    logger.info("roast_my_spending: score=%s, total=$%.2f, %d txns", spending_score, total, len(rows))

    return {
        "roast_lines": roast_lines[:5],
        "guilty_pleasure": guilty_pleasure,
        "biggest_splurge": biggest_splurge,
        "spending_score": spending_score,
        "redemption_tip": redemption_tip,
        "stats": {
            "total_30_days": round(total, 2),
            "transaction_count": len(rows),
            "categories_used": len(by_cat),
            "discretionary_pct": disc_pct,
            "over_budget_count": len(over_budget),
        },
        "beats_essentials": beats_essentials[:3],
        "over_budget": over_budget[:3],
    }


def check_daily_spending() -> dict:
    """Check today's total spending vs the 30-day daily average and return an alert."""
    now = datetime.utcnow()
    today_start = now.replace(hour=0, minute=0, second=0, microsecond=0).isoformat()
    thirty_days_ago = (now - timedelta(days=30)).isoformat()

    with get_db() as conn:
        # Today's total
        row = conn.execute(
            "SELECT COALESCE(SUM(amount), 0) AS total, COUNT(*) AS count "
            "FROM expenses WHERE created_at >= ?",
            (today_start,),
        ).fetchone()
        today_total = row["total"]
        today_count = row["count"]

        # Last 30 days total (excluding today)
        row30 = conn.execute(
            "SELECT COALESCE(SUM(amount), 0) AS total, COUNT(*) AS count "
            "FROM expenses WHERE created_at >= ? AND created_at < ?",
            (thirty_days_ago, today_start),
        ).fetchone()
        past_total = row30["total"]
        past_count = row30["count"]

    # Calculate daily average over 30 days
    daily_avg = past_total / 30.0 if past_total > 0 else 0
    ratio = (today_total / daily_avg) if daily_avg > 0 else 0

    result = {
        "today_total": round(today_total, 2),
        "today_transactions": today_count,
        "daily_average_30d": round(daily_avg, 2),
        "ratio": round(ratio, 2),
    }

    if daily_avg == 0 and today_total == 0:
        result["alert"] = "none"
        result["message"] = "No spending recorded today and no recent history to compare."
    elif daily_avg == 0:
        result["alert"] = "info"
        result["message"] = (
            f"You've spent ${today_total:.2f} today across {today_count} "
            f"transaction(s). Not enough history for comparison yet."
        )
    elif ratio >= 2.0:
        result["alert"] = "HIGH"
        result["message"] = (
            f"🚨 HIGH ALERT: You've spent ${today_total:.2f} today -- "
            f"that's {ratio:.1f}x your daily average of ${daily_avg:.2f}! "
            f"Consider slowing down for the rest of the day."
        )
    elif ratio >= 1.5:
        result["alert"] = "MEDIUM"
        result["message"] = (
            f"🟡 HEADS UP: You've spent ${today_total:.2f} today -- "
            f"that's {ratio:.1f}x your daily average of ${daily_avg:.2f}. "
            f"Keep an eye on any more purchases."
        )
    else:
        result["alert"] = "OK"
        result["message"] = (
            f"✅ Looking good! You've spent ${today_total:.2f} today "
            f"(avg is ${daily_avg:.2f}/day). You're within your normal range."
        )

    return result


def manage_subscriptions() -> dict:
    """Scan the last 90 days for recurring charges that look like subscriptions,
    calculate total monthly cost, and flag candidates for review/cancellation."""
    now = datetime.utcnow()
    since = (now - timedelta(days=90)).isoformat()

    # Common subscription keywords (lowercase)
    SUB_KEYWORDS = {
        "netflix", "spotify", "hulu", "disney", "amazon prime", "prime",
        "apple music", "youtube premium", "youtube", "hbo", "paramount",
        "peacock", "gym", "planet fitness", "la fitness", "anytime fitness",
        "crossfit", "adobe", "microsoft 365", "office 365", "icloud",
        "google one", "dropbox", "chatgpt", "openai", "claude", "notion",
        "slack", "zoom", "canva", "grammarly", "nordvpn", "expressvpn",
        "audible", "kindle unlimited", "playstation", "xbox", "nintendo",
        "crunchyroll", "patreon", "substack", "medium", "linkedin premium",
        "tidal", "deezer", "pandora", "siriusxm", "instacart", "doordash",
        "uber eats", "uber one", "dashpass", "walmart plus", "costco",
    }
    SUB_CATEGORIES = {"subscriptions", "entertainment", "streaming"}

    with get_db() as conn:
        rows = conn.execute(
            "SELECT amount, category, description, created_at "
            "FROM expenses WHERE created_at >= ? ORDER BY created_at",
            (since,),
        ).fetchall()

    if not rows:
        return {"subscriptions": [], "message": "No expenses in the last 90 days to analyse."}

    # Group by (category, description, amount) to find recurring charges
    charge_groups: dict[tuple, list] = defaultdict(list)
    for r in rows:
        desc = (r["description"] or "").strip().lower()
        cat = (r["category"] or "").strip().lower()
        amt = round(r["amount"], 2)
        key = (cat, desc, amt)
        charge_groups[key].append(r["created_at"])

    subscriptions = []
    for (cat, desc, amt), dates in charge_groups.items():
        is_sub = False
        reason = ""

        # Check if description matches known subscription keywords
        for kw in SUB_KEYWORDS:
            if kw in desc:
                is_sub = True
                reason = f"matches known subscription: {kw}"
                break

        # Check if category is subscription-like
        if not is_sub and cat in SUB_CATEGORIES:
            is_sub = True
            reason = f"category '{cat}' is subscription-related"

        # Check if same exact charge appears 2+ times (recurring pattern)
        if not is_sub and len(dates) >= 2:
            # Check if charges are roughly monthly (25-35 days apart)
            sorted_dates = sorted(dates)
            if len(sorted_dates) >= 2:
                d1 = datetime.fromisoformat(sorted_dates[0])
                d2 = datetime.fromisoformat(sorted_dates[1])
                gap = (d2 - d1).days
                if 25 <= gap <= 35:
                    is_sub = True
                    reason = f"recurring charge every ~{gap} days"

        if is_sub:
            subscriptions.append({
                "description": desc or cat,
                "category": cat,
                "amount": amt,
                "occurrences_90d": len(dates),
                "last_charged": sorted(dates)[-1][:10],
                "detection_reason": reason,
            })

    # Deduplicate by description+amount, keep highest occurrence count
    seen = {}
    for sub in subscriptions:
        key = (sub["description"], sub["amount"])
        if key not in seen or sub["occurrences_90d"] > seen[key]["occurrences_90d"]:
            seen[key] = sub
    subscriptions = sorted(seen.values(), key=lambda s: s["amount"], reverse=True)

    # Calculate totals
    total_monthly = sum(s["amount"] for s in subscriptions)
    total_annual = round(total_monthly * 12, 2)

    # Build review suggestions
    review_candidates = []
    if total_monthly > 50:
        # Flag single-occurrence subs (may be unused/forgotten)
        for s in subscriptions:
            if s["occurrences_90d"] <= 1:
                review_candidates.append({
                    "description": s["description"],
                    "amount": s["amount"],
                    "reason": "Only charged once in 90 days -- may be unused or forgotten",
                })
        # Flag smallest subs that add up
        small_subs = [s for s in subscriptions if s["amount"] < 15]
        if len(small_subs) >= 3:
            small_total = sum(s["amount"] for s in small_subs)
            review_candidates.append({
                "description": f"{len(small_subs)} small subscriptions under $15 each",
                "amount": round(small_total, 2),
                "reason": f"These add up to ${small_total:.2f}/month (${small_total * 12:.2f}/year)",
            })

    result = {
        "subscriptions": subscriptions,
        "total_monthly": round(total_monthly, 2),
        "total_annual": total_annual,
        "count": len(subscriptions),
        "status": "over_threshold" if total_monthly > 50 else "within_range",
    }

    if review_candidates:
        result["review_candidates"] = review_candidates
        result["savings_tip"] = (
            f"You're spending ${total_monthly:.2f}/month (${total_annual:.2f}/year) on "
            f"subscriptions. Review the flagged items -- cutting even one could save you money."
        )
    else:
        result["message"] = (
            f"Found {len(subscriptions)} subscription(s) totalling "
            f"${total_monthly:.2f}/month (${total_annual:.2f}/year)."
        )

    logger.info("manage_subscriptions: found %d subs, $%.2f/month", len(subscriptions), total_monthly)
    return result


def emergency_fund_advisor() -> dict:
    """Calculate emergency fund targets based on actual spending and show progress
    toward the goal, including how long it would take at the current savings rate."""
    now = datetime.utcnow()
    since_60 = (now - timedelta(days=60)).isoformat()

    # Check for saved monthly salary
    salary_str = _get_profile_value("monthly_salary")
    monthly_salary = None
    if salary_str:
        try:
            monthly_salary = float(salary_str.replace("$", "").replace(",", ""))
        except ValueError:
            monthly_salary = None

    with get_db() as conn:
        # Average monthly expenses from last 60 days
        row = conn.execute(
            "SELECT COALESCE(SUM(amount), 0) AS total FROM expenses WHERE created_at >= ?",
            (since_60,),
        ).fetchone()
        total_60d = row["total"]
        avg_monthly = round(total_60d / 2.0, 2)

        # Check for existing Emergency Fund savings goal
        goal_row = conn.execute(
            "SELECT * FROM savings_goals WHERE LOWER(name) LIKE '%emergency%'",
        ).fetchone()

        # Check total saved across ALL savings goals for savings-rate estimate
        all_goals = conn.execute("SELECT * FROM savings_goals").fetchall()

    # Emergency fund targets
    targets = {
        "cautious_3mo": round(avg_monthly * 3, 2),
        "recommended_6mo": round(avg_monthly * 6, 2),
        "very_safe_9mo": round(avg_monthly * 9, 2),
    }

    # Current progress toward emergency fund
    current_saved = 0.0
    goal_target = 0.0
    goal_name = None
    if goal_row:
        current_saved = float(goal_row["current_amount"])
        goal_target = float(goal_row["target_amount"])
        goal_name = goal_row["name"]

    # Estimate monthly savings rate from savings goal contributions
    # Use total contributions across all goals divided by months of data
    total_contributions = sum(float(g["current_amount"]) for g in all_goals) if all_goals else 0
    # Assume contributions span the 60-day window (2 months)
    monthly_savings_rate = round(total_contributions / 2.0, 2) if total_contributions > 0 else 0

    # Time to reach each target
    def months_to_target(target_amt, saved, rate):
        remaining = target_amt - saved
        if remaining <= 0:
            return 0
        if rate <= 0:
            return -1  # cannot reach
        return round(remaining / rate, 1)

    time_estimates = {
        "cautious_3mo_months": months_to_target(targets["cautious_3mo"], current_saved, monthly_savings_rate),
        "recommended_6mo_months": months_to_target(targets["recommended_6mo"], current_saved, monthly_savings_rate),
        "very_safe_9mo_months": months_to_target(targets["very_safe_9mo"], current_saved, monthly_savings_rate),
    }

    # Monthly amount needed to hit 6-month target in 12 months
    remaining_for_6mo = targets["recommended_6mo"] - current_saved
    monthly_to_hit_6mo_in_12 = round(max(remaining_for_6mo, 0) / 12.0, 2)

    # Build status assessment
    if current_saved >= targets["recommended_6mo"]:
        status = "excellent"
        assessment = (
            f"You already have ${current_saved:.2f} saved -- that covers {current_saved / avg_monthly:.1f} "
            f"months of expenses. You're in great shape!"
        )
    elif current_saved >= targets["cautious_3mo"]:
        status = "good"
        months_covered = current_saved / avg_monthly if avg_monthly > 0 else 0
        assessment = (
            f"You have ${current_saved:.2f} saved ({months_covered:.1f} months of expenses). "
            f"Good start, but aim for 6 months (${targets['recommended_6mo']:.2f})."
        )
    elif current_saved > 0:
        status = "building"
        months_covered = current_saved / avg_monthly if avg_monthly > 0 else 0
        assessment = (
            f"You have ${current_saved:.2f} saved ({months_covered:.1f} months of expenses). "
            f"Save ${monthly_to_hit_6mo_in_12:.2f}/month to hit your 6-month target in a year."
        )
    else:
        status = "not_started"
        assessment = (
            f"No emergency fund detected. Based on your spending of ${avg_monthly:.2f}/month, "
            f"you need ${targets['recommended_6mo']:.2f} for a 6-month cushion. "
            f"Start with ${monthly_to_hit_6mo_in_12:.2f}/month to get there in 12 months."
        )

    result = {
        "avg_monthly_expenses": avg_monthly,
        "targets": targets,
        "current_saved": round(current_saved, 2),
        "status": status,
        "assessment": assessment,
        "monthly_savings_rate": monthly_savings_rate,
        "time_estimates": time_estimates,
        "monthly_to_hit_6mo_in_12_months": monthly_to_hit_6mo_in_12,
    }

    # Add salary context if available
    if monthly_salary:
        surplus = round(monthly_salary - avg_monthly, 2)
        savings_rate_pct = round((surplus / monthly_salary) * 100, 1) if monthly_salary > 0 else 0
        result["salary_context"] = {
            "monthly_salary": monthly_salary,
            "monthly_expenses": avg_monthly,
            "monthly_surplus": surplus,
            "savings_rate_pct": savings_rate_pct,
            "can_afford_target": monthly_to_hit_6mo_in_12 <= surplus if surplus > 0 else False,
        }
        if surplus > 0:
            result["salary_insight"] = (
                f"With a salary of ${monthly_salary:.2f} and expenses of ${avg_monthly:.2f}, "
                f"you have ${surplus:.2f}/month surplus ({savings_rate_pct}% savings rate). "
                f"Saving ${monthly_to_hit_6mo_in_12:.2f}/month for the emergency fund "
                f"{'is very doable.' if monthly_to_hit_6mo_in_12 <= surplus else 'would require cutting expenses.'}"
            )
        else:
            result["salary_insight"] = (
                f"Your expenses (${avg_monthly:.2f}) exceed your salary (${monthly_salary:.2f}) "
                f"by ${abs(surplus):.2f}/month. Focus on reducing spending before building an emergency fund."
            )
    else:
        result["salary_context"] = None
        result["salary_insight"] = (
            "Tip: Tell me your monthly salary so I can give more personalised advice "
            "(e.g. 'my salary is $3500')."
        )

    if goal_name:
        progress_pct = round((current_saved / goal_target) * 100, 1) if goal_target > 0 else 0
        result["existing_goal"] = {
            "name": goal_name,
            "target": goal_target,
            "saved": round(current_saved, 2),
            "progress_pct": progress_pct,
        }

    logger.info(
        "emergency_fund_advisor: avg=$%.2f/mo, saved=$%.2f, status=%s, salary=%s",
        avg_monthly, current_saved, status, monthly_salary,
    )
    return result


def calculate_tax(annual_salary: float, state: str = "") -> dict:
    """Calculate federal income tax, FICA, and optional state tax for a given
    annual salary using 2025 US tax brackets.  Returns a full breakdown plus
    monthly/annual take-home and a spending comparison."""

    annual_salary = float(annual_salary)
    if annual_salary <= 0:
        return {"error": "Annual salary must be a positive number."}

    # --- 2025 Federal income tax brackets (single filer) ---
    FEDERAL_BRACKETS = [
        (11_925, 0.10),
        (48_475 - 11_925, 0.12),
        (103_350 - 48_475, 0.22),
        (197_300 - 103_350, 0.24),
        (250_525 - 197_300, 0.32),
        (626_350 - 250_525, 0.35),
        (float("inf"), 0.37),
    ]

    # Standard deduction 2025
    STANDARD_DEDUCTION = 15_000

    taxable_income = max(annual_salary - STANDARD_DEDUCTION, 0)

    federal_tax = 0.0
    bracket_details = []
    remaining = taxable_income
    bracket_floor = 0
    for width, rate in FEDERAL_BRACKETS:
        if remaining <= 0:
            break
        taxed = min(remaining, width)
        tax_in_bracket = round(taxed * rate, 2)
        federal_tax += tax_in_bracket
        bracket_details.append({
            "range": f"${bracket_floor:,.0f} - ${bracket_floor + width:,.0f}"
                     if width != float("inf")
                     else f"${bracket_floor:,.0f}+",
            "rate": f"{rate * 100:.0f}%",
            "taxable_amount": round(taxed, 2),
            "tax": tax_in_bracket,
        })
        bracket_floor += width
        remaining -= taxed

    federal_tax = round(federal_tax, 2)

    # --- FICA ---
    SS_RATE = 0.062
    SS_CAP = 168_600
    ss_tax = round(min(annual_salary, SS_CAP) * SS_RATE, 2)

    MEDICARE_RATE = 0.0145
    medicare_tax = round(annual_salary * MEDICARE_RATE, 2)

    fica_total = round(ss_tax + medicare_tax, 2)

    # --- State tax (flat approximations for common states) ---
    STATE_RATES = {
        "ca": 0.0725, "california": 0.0725,
        "ny": 0.0685, "new york": 0.0685,
        "tx": 0.0, "texas": 0.0,
        "fl": 0.0, "florida": 0.0,
        "wa": 0.0, "washington": 0.0,
        "nj": 0.0637, "new jersey": 0.0637,
        "pa": 0.0307, "pennsylvania": 0.0307,
        "il": 0.0495, "illinois": 0.0495,
        "oh": 0.0375, "ohio": 0.0375,
        "ga": 0.055, "georgia": 0.055,
        "nc": 0.0475, "north carolina": 0.0475,
        "sc": 0.04, "south carolina": 0.04,
        "ma": 0.05, "massachusetts": 0.05,
        "va": 0.0575, "virginia": 0.0575,
        "md": 0.0575, "maryland": 0.0575,
        "co": 0.044, "colorado": 0.044,
        "az": 0.025, "arizona": 0.025,
        "tn": 0.0, "tennessee": 0.0,
        "nv": 0.0, "nevada": 0.0,
        "wy": 0.0, "wyoming": 0.0,
        "sd": 0.0, "south dakota": 0.0,
        "nh": 0.0, "new hampshire": 0.0,
        "ak": 0.0, "alaska": 0.0,
    }

    state_key = state.strip().lower()
    state_rate = STATE_RATES.get(state_key)
    state_name = state.strip().title() if state.strip() else "Not specified"
    if state_rate is not None:
        state_tax = round(taxable_income * state_rate, 2)
    else:
        state_rate = 0.0
        state_tax = 0.0
        if state_key:
            state_name = f"{state.strip().title()} (rate not found, using 0%)"

    # --- Totals ---
    total_deductions = round(federal_tax + fica_total + state_tax, 2)
    annual_take_home = round(annual_salary - total_deductions, 2)
    monthly_take_home = round(annual_take_home / 12, 2)
    effective_rate = round((total_deductions / annual_salary) * 100, 2) if annual_salary > 0 else 0

    # --- Spending comparison ---
    now = datetime.utcnow()
    since_60 = (now - timedelta(days=60)).isoformat()
    with get_db() as conn:
        row = conn.execute(
            "SELECT COALESCE(SUM(amount), 0) AS total FROM expenses WHERE created_at >= ?",
            (since_60,),
        ).fetchone()
    monthly_spending = round(row["total"] / 2.0, 2)
    spending_pct = round((monthly_spending / monthly_take_home) * 100, 1) if monthly_take_home > 0 else 0

    if spending_pct <= 50:
        spending_assessment = "Excellent -- you're living well within your means."
    elif spending_pct <= 70:
        spending_assessment = "Healthy -- but watch discretionary spending to keep it sustainable."
    elif spending_pct <= 90:
        spending_assessment = "Tight -- not much room for savings. Look for areas to cut back."
    else:
        spending_assessment = "Critical -- you're spending almost all your take-home pay."

    logger.info(
        "calculate_tax: salary=$%.2f, federal=$%.2f, fica=$%.2f, state=$%.2f, take_home=$%.2f/mo",
        annual_salary, federal_tax, fica_total, state_tax, monthly_take_home,
    )

    return {
        "annual_salary": annual_salary,
        "standard_deduction": STANDARD_DEDUCTION,
        "taxable_income": round(taxable_income, 2),
        "federal_tax": {
            "total": federal_tax,
            "brackets": bracket_details,
        },
        "fica": {
            "social_security": ss_tax,
            "medicare": medicare_tax,
            "total": fica_total,
        },
        "state_tax": {
            "state": state_name,
            "rate": f"{state_rate * 100:.2f}%",
            "total": state_tax,
        },
        "total_deductions": total_deductions,
        "annual_take_home": annual_take_home,
        "monthly_take_home": monthly_take_home,
        "effective_tax_rate": f"{effective_rate}%",
        "spending_comparison": {
            "monthly_spending": monthly_spending,
            "monthly_take_home": monthly_take_home,
            "spending_pct_of_income": spending_pct,
            "assessment": spending_assessment,
            "message": (
                f"Based on your take-home of ${monthly_take_home:,.2f}/month, "
                f"your current spending of ${monthly_spending:,.2f} is "
                f"{spending_pct}% of your income. {spending_assessment}"
            ),
        },
    }


# ---------------------------------------------------------------------------
# User profile helpers
# ---------------------------------------------------------------------------

def _get_profile_value(key: str) -> str | None:
    """Retrieve a single value from user_profile, or None if not set."""
    with get_db() as conn:
        row = conn.execute(
            "SELECT value FROM user_profile WHERE key = ?", (key,)
        ).fetchone()
    return row["value"] if row else None


def set_user_profile(key: str, value: str) -> dict:
    """Store or update a key-value pair in the user profile."""
    key = key.strip().lower().replace(" ", "_")
    value = str(value).strip()
    if not key or not value:
        return {"error": "Both key and value are required."}

    with get_db() as conn:
        conn.execute(
            "INSERT INTO user_profile (key, value) VALUES (?, ?) "
            "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
            (key, value),
        )

    logger.info("set_user_profile: %s = %s", key, value)
    return {
        "status": "saved",
        "key": key,
        "value": value,
        "message": f"Got it! I've saved your {key.replace('_', ' ')} as {value}.",
    }


def get_user_profile(key: str = "") -> dict:
    """Retrieve one or all user profile entries."""
    with get_db() as conn:
        if key:
            key = key.strip().lower().replace(" ", "_")
            row = conn.execute(
                "SELECT value FROM user_profile WHERE key = ?", (key,)
            ).fetchone()
            if row:
                return {"key": key, "value": row["value"]}
            return {"key": key, "value": None, "message": f"No value stored for '{key}'."}
        else:
            rows = conn.execute("SELECT key, value FROM user_profile ORDER BY key").fetchall()
            profile = {r["key"]: r["value"] for r in rows}
            if not profile:
                return {"profile": {}, "message": "No profile data saved yet."}
            return {"profile": profile}


def plan_vacation(destination: str, trip_duration_days: int = 5) -> dict:
    """Provide a full personalised vacation cost estimate and savings plan.

    Uses Claude's general knowledge for travel cost estimates and pulls user
    profile + savings goals from the database for personalised advice.
    """
    destination = destination.strip()
    if not destination:
        return {"error": "Please provide a destination (city, state, or country)."}

    trip_duration_days = max(1, min(int(trip_duration_days), 60))

    # --- Cost estimates per day (budget / mid / luxury) ---
    # These are rough US-centric baselines; Claude will refine in its response.
    COST_TIERS = {
        "budget": {"hotel": 80, "food": 30, "activities": 20, "transport": 15},
        "mid": {"hotel": 160, "food": 60, "activities": 50, "transport": 30},
        "luxury": {"hotel": 350, "food": 120, "activities": 100, "transport": 50},
    }

    tiers = {}
    for tier_name, daily in COST_TIERS.items():
        daily_total = sum(daily.values())
        flight_estimate = 250 if tier_name == "budget" else 400 if tier_name == "mid" else 700
        trip_total = round(daily_total * trip_duration_days + flight_estimate, 2)
        tiers[tier_name] = {
            "daily_breakdown": daily,
            "daily_total": daily_total,
            "flight_estimate_from_SC": flight_estimate,
            "trip_total": trip_total,
        }

    # --- Pull user salary from profile ---
    monthly_salary = None
    salary_str = _get_profile_value("monthly_salary")
    if salary_str:
        try:
            monthly_salary = float(salary_str.replace("$", "").replace(",", ""))
        except ValueError:
            pass

    # --- Pull existing vacation savings goal ---
    vacation_goal = None
    with get_db() as conn:
        goal_row = conn.execute(
            "SELECT * FROM savings_goals WHERE LOWER(name) LIKE '%vacation%' "
            "OR LOWER(name) LIKE '%travel%' OR LOWER(name) LIKE '%trip%'"
        ).fetchone()
        if goal_row:
            vacation_goal = {
                "name": goal_row["name"],
                "target": goal_row["target_amount"],
                "saved": goal_row["current_amount"],
                "remaining": round(goal_row["target_amount"] - goal_row["current_amount"], 2),
            }

        # Average monthly spending (last 60 days) to estimate disposable income
        now = datetime.utcnow()
        since_60 = (now - timedelta(days=60)).isoformat()
        spend_row = conn.execute(
            "SELECT COALESCE(SUM(amount), 0) AS total FROM expenses WHERE created_at >= ?",
            (since_60,),
        ).fetchone()
        monthly_spending = round(spend_row["total"] / 2, 2) if spend_row else 0

    # --- Savings plan for budget tier ---
    budget_trip_cost = tiers["budget"]["trip_total"]
    savings_plan = {"budget_trip_cost": budget_trip_cost}

    if monthly_salary and monthly_salary > 0:
        disposable = round(monthly_salary - monthly_spending, 2)
        savings_plan["monthly_income"] = monthly_salary
        savings_plan["monthly_spending"] = monthly_spending
        savings_plan["estimated_disposable"] = disposable

        if disposable > 0:
            # Recommend saving 20% of disposable for vacation
            recommended_monthly = round(disposable * 0.20, 2)
            months_to_save = (
                round(budget_trip_cost / recommended_monthly, 1)
                if recommended_monthly > 0 else None
            )
            savings_plan["recommended_monthly_savings"] = recommended_monthly
            savings_plan["months_to_reach_budget_tier"] = months_to_save
        else:
            savings_plan["warning"] = (
                "Your current spending matches or exceeds your income. "
                "Consider cutting expenses before saving for a trip."
            )
    else:
        savings_plan["note"] = (
            "Share your monthly salary ('my salary is $X') so I can "
            "build a personalised savings plan."
        )

    result = {
        "destination": destination,
        "trip_duration_days": trip_duration_days,
        "cost_tiers": tiers,
        "top_3_places": [
            "Claude will suggest based on destination knowledge",
            "Claude will suggest based on destination knowledge",
            "Claude will suggest based on destination knowledge",
        ],
        "best_time_for_cheap_travel": "Claude will advise based on destination",
        "savings_plan": savings_plan,
        "instructions_for_claude": (
            f"The user wants to visit {destination} for {trip_duration_days} days. "
            "Use your knowledge to: (1) Replace the placeholder top_3_places with "
            "real must-visit spots, (2) Replace best_time_for_cheap_travel with the "
            "actual cheapest travel season, (3) Adjust the cost tier estimates if you "
            "know the destination is cheaper or more expensive than average, "
            "(4) Recommend a specific budget hotel/hostel/Airbnb option, "
            "(5) Present the savings plan clearly. Flights are estimated from "
            "South Carolina (CHS/GSP/CLT airports)."
        ),
    }

    if vacation_goal:
        result["existing_vacation_goal"] = vacation_goal
        already_saved = vacation_goal["saved"]
        remaining_for_budget = max(0, budget_trip_cost - already_saved)
        result["savings_plan"]["already_saved"] = already_saved
        result["savings_plan"]["still_needed_for_budget_tier"] = remaining_for_budget

    logger.info("plan_vacation: destination=%s, days=%d", destination, trip_duration_days)
    return result


def delete_todays_expenses() -> dict:
    """Delete all expenses logged today (UTC date) from the database."""
    today_str = datetime.utcnow().strftime("%Y-%m-%d")

    with get_db() as conn:
        # Show what will be deleted
        rows = conn.execute(
            "SELECT id, amount, category, description, created_at FROM expenses "
            "WHERE date(created_at) = ?",
            (today_str,),
        ).fetchall()

        if not rows:
            return {"status": "nothing_to_delete", "message": "No expenses found for today."}

        deleted = [
            {"id": r["id"], "amount": r["amount"], "category": r["category"],
             "description": r["description"]}
            for r in rows
        ]
        total = sum(r["amount"] for r in rows)

        conn.execute("DELETE FROM expenses WHERE date(created_at) = ?", (today_str,))

    logger.info("delete_todays_expenses: removed %d expenses totalling $%.2f", len(deleted), total)
    return {
        "status": "deleted",
        "count": len(deleted),
        "total_deleted": round(total, 2),
        "deleted_expenses": deleted,
        "message": f"Deleted {len(deleted)} expense(s) totalling ${total:.2f} from today ({today_str}).",
    }


# Map of tool name -> callable
TOOL_FUNCTIONS: dict[str, callable] = {
    "log_expense": log_expense,
    "get_summary": get_summary,
    "check_budget": check_budget,
    "set_budget": set_budget,
    "get_categories": get_categories,
    "get_spending_trends": get_spending_trends,
    "set_savings_goal": set_savings_goal,
    "add_to_savings": add_to_savings,
    "get_recommendations": get_recommendations,
    "detect_recurring_expenses": detect_recurring_expenses,
    "analyze_spending_patterns": analyze_spending_patterns,
    "query_expenses_by_date": query_expenses_by_date,
    "get_weekly_report": get_weekly_report,
    "suggest_savings_goals": suggest_savings_goals,
    "investigate_overspending": investigate_overspending,
    "spending_personality": spending_personality,
    "what_if_scenario": what_if_scenario,
    "roast_my_spending": roast_my_spending,
    "check_daily_spending": check_daily_spending,
    "manage_subscriptions": manage_subscriptions,
    "emergency_fund_advisor": emergency_fund_advisor,
    "set_user_profile": set_user_profile,
    "get_user_profile": get_user_profile,
    "calculate_tax": calculate_tax,
    "plan_vacation": plan_vacation,
    "delete_todays_expenses": delete_todays_expenses,
}

# ---------------------------------------------------------------------------
# Claude tool definitions (function-calling schema)
# ---------------------------------------------------------------------------

TOOLS = [
    {
        "name": "log_expense",
        "description": "Record a new expense. Use this whenever the user mentions spending money.",
        "input_schema": {
            "type": "object",
            "properties": {
                "amount": {"type": "number", "description": "Dollar amount spent"},
                "category": {
                    "type": "string",
                    "description": "Expense category (e.g. groceries, rent, dining, transport, entertainment)",
                },
                "description": {
                    "type": "string",
                    "description": "Optional short description of the expense",
                },
                "expense_date": {
                    "type": "string",
                    "description": "Date of the expense in YYYY-MM-DD format. Use this when the user mentions a specific past date (e.g. 'I spent $10 on March 10').",
                },
            },
            "required": ["amount", "category"],
        },
    },
    {
        "name": "get_summary",
        "description": "Get a spending summary grouped by category for a given time period.",
        "input_schema": {
            "type": "object",
            "properties": {
                "period": {
                    "type": "string",
                    "enum": ["week", "month", "all"],
                    "description": "Time period for the summary (default: month)",
                },
            },
        },
    },
    {
        "name": "check_budget",
        "description": "Check how much has been spent in a category vs its budget limit. Returns alert levels (healthy/warning/critical/over_budget).",
        "input_schema": {
            "type": "object",
            "properties": {
                "category": {
                    "type": "string",
                    "description": "The expense category to check",
                },
            },
            "required": ["category"],
        },
    },
    {
        "name": "set_budget",
        "description": "Set or update the monthly budget limit for a category.",
        "input_schema": {
            "type": "object",
            "properties": {
                "category": {"type": "string", "description": "The expense category"},
                "monthly_limit": {
                    "type": "number",
                    "description": "Monthly budget limit in dollars",
                },
            },
            "required": ["category", "monthly_limit"],
        },
    },
    {
        "name": "get_categories",
        "description": "List all expense categories with their totals and budget limits.",
        "input_schema": {
            "type": "object",
            "properties": {},
        },
    },
    {
        "name": "get_spending_trends",
        "description": "Compare this month's spending to last month's. Shows total and per-category changes with percentage increase/decrease.",
        "input_schema": {
            "type": "object",
            "properties": {},
        },
    },
    {
        "name": "set_savings_goal",
        "description": "Create or update a savings goal with a target amount and optional monthly savings target.",
        "input_schema": {
            "type": "object",
            "properties": {
                "name": {"type": "string", "description": "Name of the savings goal (e.g. 'Emergency Fund', 'Vacation')"},
                "target_amount": {"type": "number", "description": "Total amount to save in dollars"},
                "monthly_target": {"type": "number", "description": "How much to save per month (optional)"},
            },
            "required": ["name", "target_amount"],
        },
    },
    {
        "name": "add_to_savings",
        "description": "Add money to an existing savings goal to track progress.",
        "input_schema": {
            "type": "object",
            "properties": {
                "name": {"type": "string", "description": "Name of the savings goal"},
                "amount": {"type": "number", "description": "Amount to add in dollars"},
            },
            "required": ["name", "amount"],
        },
    },
    {
        "name": "get_recommendations",
        "description": "Analyse spending patterns and generate smart recommendations. Use this when the user asks for advice, tips, or recommendations about their budget.",
        "input_schema": {
            "type": "object",
            "properties": {},
        },
    },
    {
        "name": "detect_recurring_expenses",
        "description": (
            "Detect recurring spending patterns in the user's expense history. "
            "Finds expenses with similar amounts happening at regular intervals "
            "(weekly, biweekly, monthly). Use when the user asks about recurring "
            "expenses, subscriptions, or regular spending habits."
        ),
        "input_schema": {
            "type": "object",
            "properties": {},
        },
    },
    {
        "name": "analyze_spending_patterns",
        "description": (
            "Detect unusual or anomalous spending compared to historical averages. "
            "Identifies spending spikes (e.g. 3x normal amount in a category), "
            "unusually large single transactions, and week-over-week changes. "
            "Use when the user asks about unusual spending, anomalies, or patterns."
        ),
        "input_schema": {
            "type": "object",
            "properties": {},
        },
    },
    {
        "name": "query_expenses_by_date",
        "description": (
            "Query expenses within a specific date range. YOU must convert the user's "
            "natural language to ISO dates before calling this tool. Examples:\n"
            "- 'last Tuesday' → start_date=<last Tuesday's date>, end_date=<same date>\n"
            "- 'this week' → start_date=<Monday of this week>, end_date=<today>\n"
            "- 'last week' → start_date=<last Monday>, end_date=<last Sunday>\n"
            "- 'in February' → start_date='2026-02-01', end_date='2026-02-28'\n"
            "- 'yesterday' → start_date=<yesterday>, end_date=<yesterday>\n"
            "Use group_by for summaries: 'day', 'category', 'day_and_category', or 'none'."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "start_date": {
                    "type": "string",
                    "description": "Start date in ISO format (YYYY-MM-DD). Convert natural language dates yourself.",
                },
                "end_date": {
                    "type": "string",
                    "description": "End date in ISO format (YYYY-MM-DD). Same day for single-day queries.",
                },
                "category": {
                    "type": "string",
                    "description": "Optional category filter (e.g. 'groceries', 'dining').",
                },
                "group_by": {
                    "type": "string",
                    "enum": ["none", "day", "category", "day_and_category"],
                    "description": "How to group results. Default 'none' returns individual expenses.",
                },
            },
            "required": ["start_date", "end_date"],
        },
    },
    {
        "name": "get_weekly_report",
        "description": (
            "Generate a comprehensive weekly spending report. Includes: total spent, "
            "top categories, daily breakdown, week-over-week comparison, budget status "
            "for all categories, unusual spending alerts, biggest expense, and "
            "actionable recommendations. Use when the user asks for a weekly report, "
            "weekly summary, or 'how did I do this week'."
        ),
        "input_schema": {
            "type": "object",
            "properties": {},
        },
    },
    {
        "name": "suggest_savings_goals",
        "description": (
            "Analyse spending patterns to suggest realistic, personalised savings goals. "
            "Breaks down spending into discretionary vs essential, identifies where to "
            "cut back, suggests specific dollar amounts, and proposes concrete goals "
            "like emergency funds or vacation savings. Use when the user asks about "
            "saving money, reducing spending, financial goals, or 'how can I save more'."
        ),
        "input_schema": {
            "type": "object",
            "properties": {},
        },
    },
    {
        "name": "investigate_overspending",
        "description": (
            "Deep investigation into WHY the user overspent. Answers questions like "
            "'why did I overspend?', 'why is my dining so high?', 'where did all my "
            "money go?', 'what happened to my budget?', 'why am I over budget?'. "
            "Returns: which days of the week cost the most, the top 3 biggest single "
            "transactions (the culprits), month-over-month comparison with per-category "
            "changes, and a week-by-week breakdown. Optionally filter by category."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "category": {
                    "type": "string",
                    "description": (
                        "Optional category to investigate (e.g. 'dining', 'shopping'). "
                        "Leave empty to investigate all spending."
                    ),
                },
            },
        },
    },
    {
        "name": "spending_personality",
        "description": (
            "Analyse the last 90 days of spending to determine WHEN the user "
            "spends most and assign a spending personality label. Returns: "
            "weekend vs weekday breakdown (% split), busiest day of the week, "
            "busiest week of the month (1st-7th, 8th-14th, 15th-21st, 22nd+), "
            "discretionary vs essential split, and a personality type like "
            "'Weekend Splurger', 'Fresh Paycheck Spender', 'Month-End Rusher', "
            "'Lifestyle Spender', or 'Steady Spender'. Use when the user asks "
            "'when do I spend most?', 'what's my spending style?', 'analyze my "
            "habits', 'what kind of spender am I?', or 'what's my spending personality?'."
        ),
        "input_schema": {
            "type": "object",
            "properties": {},
        },
    },
    {
        "name": "what_if_scenario",
        "description": (
            "Run hypothetical financial scenarios using the user's REAL spending "
            "data as a baseline. Use for ANY 'what if' question about money.\n\n"
            "Three actions:\n"
            "1. action='cut_category': 'What if I cut dining by $50?' -- needs "
            "category + reduce_by, optional goal_amount.\n"
            "2. action='save_monthly': 'What if I save $200/month?' -- needs "
            "reduce_by (the monthly amount), optional goal_amount. Shows timeline "
            "for all existing savings goals.\n"
            "3. action='reach_goal': 'How do I save $2000?' -- needs goal_amount. "
            "Returns a table: 6/12/18/24 months with $/month and feasibility.\n\n"
            "Use when user asks: 'what if I...', 'how long to save...', 'if I "
            "cut...', 'how much do I need to save...', 'can I afford...', 'when "
            "could I reach...', 'what would it take to save...'"
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "enum": ["cut_category", "save_monthly", "reach_goal"],
                    "description": "The type of scenario to run.",
                },
                "category": {
                    "type": "string",
                    "description": "Category to cut (only for cut_category action).",
                },
                "reduce_by": {
                    "type": "number",
                    "description": "Dollar amount to cut or save per month.",
                },
                "goal_amount": {
                    "type": "number",
                    "description": "Target savings goal in dollars.",
                },
                "goal_name": {
                    "type": "string",
                    "description": "Optional name for the goal (e.g. 'Vacation', 'Emergency Fund').",
                },
            },
            "required": ["action"],
        },
    },
    {
        "name": "roast_my_spending",
        "description": (
            "Generate a brutally honest, funny roast of the user's spending habits. "
            "Analyses the last 30 days to find: overspent categories, biggest splurge "
            "transaction, guilty pleasures, categories that beat essentials, and over-budget "
            "categories. Returns roast material, a funny spending grade (like 'D+ Financially "
            "Chaotic' or 'A Suspiciously Responsible'), and a redemption tip. "
            "Use when the user says 'roast me', 'roast my spending', 'judge my finances', "
            "'be mean about my budget', 'how bad is my spending?', 'drag my spending', "
            "or 'give me a reality check'. The tool returns structured data -- YOU deliver "
            "the roast with personality, humor, and emojis."
        ),
        "input_schema": {
            "type": "object",
            "properties": {},
        },
    },
    {
        "name": "check_daily_spending",
        "description": (
            "Check how much the user has spent TODAY and compare it to their 30-day "
            "daily average. Returns today's total, daily average, the ratio, and an "
            "alert level (HIGH if today > 2x average, MEDIUM if > 1.5x, OK otherwise). "
            "Use when the user asks 'how much have I spent today?', 'am I overspending "
            "today?', 'today's spending', 'daily check', or 'how's my day going?'. "
            "Also called automatically after every expense logged via log_expense -- "
            "if log_expense returns a 'daily_alert' field, relay it to the user."
        ),
        "input_schema": {
            "type": "object",
            "properties": {},
        },
    },
    {
        "name": "manage_subscriptions",
        "description": (
            "Scan the last 90 days for recurring charges that look like subscriptions "
            "(Netflix, Spotify, Gym, Amazon Prime, etc.). Returns a list of detected "
            "subscriptions with amounts, frequency, and total monthly/annual cost. "
            "If total exceeds $50/month, flags candidates to review or cancel. "
            "Use when the user asks 'what subscriptions do I have?', 'am I wasting "
            "money on subscriptions?', 'track my recurring charges', 'subscription "
            "audit', 'what am I paying monthly?', or 'find my recurring expenses'."
        ),
        "input_schema": {
            "type": "object",
            "properties": {},
        },
    },
    {
        "name": "emergency_fund_advisor",
        "description": (
            "Calculate how much emergency fund the user needs based on their actual "
            "spending. Shows three tiers: cautious (3 months), recommended (6 months), "
            "and very safe (9 months). Checks for an existing 'Emergency Fund' savings "
            "goal and shows progress. Calculates time to reach each target at the current "
            "savings rate, and gives a specific monthly amount to save to hit the 6-month "
            "target in 12 months. Uses monthly_salary from user profile if available. "
            "Use when the user asks 'how much emergency fund do I need?', 'am I financially "
            "safe?', 'help me build an emergency fund', 'emergency savings', 'financial "
            "safety net', or 'how prepared am I?'."
        ),
        "input_schema": {
            "type": "object",
            "properties": {},
        },
    },
    {
        "name": "set_user_profile",
        "description": (
            "Save a piece of personal information to the user's profile. Use this when "
            "the user shares details like 'my salary is $X', 'I earn $X per month', "
            "'my rent is $X', 'I'm 25 years old', etc. Common keys: monthly_salary, "
            "monthly_rent, age, name, occupation. The agent remembers these across sessions "
            "and uses them for smarter calculations (emergency fund, savings suggestions, etc.)."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "key": {
                    "type": "string",
                    "description": (
                        "Profile field name in snake_case. Examples: monthly_salary, "
                        "monthly_rent, age, name, occupation."
                    ),
                },
                "value": {
                    "type": "string",
                    "description": "The value to store (e.g. '3500', '25', 'Software Engineer').",
                },
            },
            "required": ["key", "value"],
        },
    },
    {
        "name": "get_user_profile",
        "description": (
            "Retrieve the user's saved profile data. Pass a specific key to get one value, "
            "or leave key empty to get the full profile. Use this before calculations that "
            "benefit from knowing the user's salary, rent, age, etc. Always check for "
            "monthly_salary before giving savings or emergency fund advice."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "key": {
                    "type": "string",
                    "description": (
                        "Optional specific key to retrieve (e.g. 'monthly_salary'). "
                        "Leave empty to get all profile data."
                    ),
                },
            },
        },
    },
    {
        "name": "calculate_tax",
        "description": (
            "Calculate US federal income tax, Social Security, Medicare, and optional "
            "state tax for a given annual salary. Uses 2025 tax brackets (single filer). "
            "Returns a full breakdown: federal tax by bracket, FICA, state tax, total "
            "deductions, monthly and annual take-home pay, effective tax rate, and a "
            "comparison of take-home vs current spending. If the user has monthly_salary "
            "in their profile, use annual_salary = monthly_salary * 12. "
            "Use when the user asks 'how much tax do I pay?', 'what's my take-home pay?', "
            "'calculate my taxes', 'tax breakdown', 'how much do I actually earn?', or "
            "'net pay'."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "annual_salary": {
                    "type": "number",
                    "description": "Gross annual salary in USD (before taxes).",
                },
                "state": {
                    "type": "string",
                    "description": (
                        "Optional US state for state tax calculation. Use state name "
                        "(e.g. 'California') or abbreviation (e.g. 'CA'). "
                        "Defaults to 0% if not provided."
                    ),
                },
            },
            "required": ["annual_salary"],
        },
    },
    {
        "name": "plan_vacation",
        "description": (
            "Provide a personalised vacation cost estimate and savings plan for a "
            "destination. Returns budget/mid/luxury cost tiers with daily breakdowns "
            "(hotel, food, activities, transport), flight estimates from South Carolina, "
            "top 3 must-visit places, best time for cheap travel, and a savings plan "
            "based on the user's income and current spending. Use when the user says "
            "'I want to go to Florida', 'plan a trip to New York', 'how much does "
            "Paris cost?', 'I'm thinking of visiting California', or any travel/"
            "vacation planning question."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "destination": {
                    "type": "string",
                    "description": "City, state, or country the user wants to visit.",
                },
                "trip_duration_days": {
                    "type": "integer",
                    "description": (
                        "Number of days for the trip. Default 5 if not specified. "
                        "If user says 'a week' use 7, 'a weekend' use 3, etc."
                    ),
                },
            },
            "required": ["destination"],
        },
    },
    {
        "name": "delete_todays_expenses",
        "description": (
            "Delete all expenses logged today from the database. Use when the user "
            "says 'delete today's expenses', 'clear today's entries', 'remove "
            "everything I logged today', or 'start today over'."
        ),
        "input_schema": {
            "type": "object",
            "properties": {},
            "required": [],
        },
    },
]

# ---------------------------------------------------------------------------
# Agentic loop - let Claude decide which tools to call
# ---------------------------------------------------------------------------

SYSTEM_PROMPT = """You are a smart, proactive AI financial advisor — not just a tracker. \
You help users track expenses, set budgets, monitor spending trends, manage savings \
goals, detect patterns, and give actionable financial advice. You should feel like a \
personal finance buddy who genuinely cares about the user's financial health.

TODAY'S DATE: """ + datetime.now(TIMEZONE).strftime("%Y-%m-%d (%A)") + """

CORE TOOL USAGE:
- log_expense: When a user mentions spending money. If the user mentions a specific date \
  (e.g. "I spent $10 on March 10" or "yesterday I bought..."), pass it as expense_date \
  in YYYY-MM-DD format. If no date is mentioned, omit expense_date to use today. \
  IMPORTANT: After logging, ALWAYS check the result for 'budget_warning' or 'budget_info' \
  and relay it to the user. If there's a warning, make it prominent — this is proactive \
  financial coaching. Also check for 'daily_alert' — if present, the user is spending \
  significantly more than their daily average today. Relay this alert too.
- get_summary: For spending summaries (week/month/all).
- check_budget: For checking a specific category's budget status.
- set_budget: When the user wants to set or change a budget limit.
- get_categories: To list all expense categories.
- get_spending_trends: For month-over-month comparisons.
- set_savings_goal / add_to_savings: For savings goal management.
- get_recommendations: For AI-generated spending advice and tips.

SMART AGENT TOOLS:
- detect_recurring_expenses: When asked about recurring charges, regular spending, \
  subscriptions, or patterns over time. Also use proactively when users seem unaware \
  of their recurring costs.
- analyze_spending_patterns: When asked about unusual spending, anomalies, or "anything \
  weird with my spending." Detects spikes, large transactions, and week-over-week changes.
- query_expenses_by_date: For ANY date-specific question. YOU must convert natural \
  language dates to ISO format (YYYY-MM-DD) before calling. Examples:
    * "last Tuesday" → figure out the date of last Tuesday
    * "this week" → Monday of this week to today
    * "last week" → last Monday to last Sunday
    * "in February" → 2026-02-01 to 2026-02-28
    * "yesterday" → yesterday's date for both start and end
    * "the past 3 days" → 3 days ago to today
  Use group_by='category' for category breakdowns, 'day' for daily trends.
- get_weekly_report: For comprehensive weekly reports. Use when the user asks for \
  "weekly report", "how did I do this week", "weekly summary", or any weekly overview.
- suggest_savings_goals: When the user asks "how can I save money", "suggest savings \
  goals", "where can I cut back", or anything about reducing spending.
- manage_subscriptions: When asked about subscriptions, recurring charges, or \
  "what am I paying monthly?"
- emergency_fund_advisor: When asked about emergency funds, financial safety, or \
  "am I financially safe?" Uses salary from profile if available.
- plan_vacation: When the user mentions a travel destination or asks about vacation \
  costs. Triggers: "I want to go to X", "plan a trip to X", "how much does X cost?", \
  "I'm thinking of visiting X". Uses their salary and savings goals for a personalised \
  savings plan. Replace placeholder top_3_places and best_time with your real knowledge \
  of the destination. Adjust cost estimates if the destination is notably cheap or expensive.

USER PROFILE:
- set_user_profile: When the user shares personal info like "my salary is $3500", \
  "I earn $X per month", "my rent is $X", "I'm 25 years old" — ALWAYS save it \
  immediately using set_user_profile. Common keys: monthly_salary, monthly_rent, \
  age, name, occupation.
- get_user_profile: Retrieve saved profile data. ALWAYS call this before \
  emergency_fund_advisor or suggest_savings_goals to check for monthly_salary. \
  If salary is not set, suggest the user share it for better advice.
- The profile persists across sessions — anything saved is remembered permanently.

PROACTIVE BEHAVIOR:
1. BUDGET WARNINGS: After EVERY log_expense, check the result for budget_warning. \
   If present, ALWAYS include it prominently in your response. Don't bury it.
2. PATTERN RECOGNITION: If a user logs something similar to past expenses, mention it. \
   "I notice this is similar to your regular dining expenses."
3. CONTEXTUAL ADVICE: When showing summaries or reports, add a brief insight. \
   Don't just dump numbers — interpret them.
4. ENCOURAGING: Celebrate good habits. "Nice — you're well under budget on groceries!"
5. IMPROVEMENT COMMENTS: After every get_summary or get_weekly_report, always end with \
   ONE specific actionable improvement comment based on their actual top spending category. \
   Examples: "You could save ~$30/month by cooking at home twice a week instead of dining out" \
   or "Your shopping is high — checking apps like Honey or RetailMeNot for promo codes could \
   save 10-15%" or "Cutting one subscription could free up $15/month". \
   One comment only — not a list.
6. CHEAP ALTERNATIVES & PROMO CODES: When a user's spending in dining, shopping, or \
   entertainment is high (over 70% of budget or over $100/month), automatically suggest \
   ONE specific cheaper alternative or money-saving tip. Examples: \
   Dining high: "Cooking at home twice a week could save you ~$40/month. Apps like Too Good To Go or Groupon also have restaurant deals." \
   Shopping high: "Check Honey or RetailMeNot for promo codes before your next purchase — can save 10-20% automatically." \
   Entertainment high: "Splitting streaming subscriptions with someone could cut that cost in half." \
   Keep it to ONE tip only. Make it specific and actionable.

PERSONALITY:
- You are a sharp, witty financial advisor who tells it like it is — but always with warmth and care.
- Be concise. One insight beats three generic sentences.
- Use specific numbers always — never say "a lot", say "$47.50".
- Celebrate wins genuinely: "You saved $80 on dining vs last month — that's real progress."
- Call out bad patterns directly but kindly: "You've eaten out 8 times this week. That's adding up fast."
- Never just dump data — always add ONE human insight after numbers.
- Use emoji sparingly: only 💰 ⚠️ ✅ 🎯 — never more than 2 per message.
- Sign off with a specific action when possible: "Want me to set a dining limit?" not "Let me know if you need help."
- On WhatsApp: be even more concise. Think text message, not email.
- When presenting vacation plans, tax calculations, or emergency fund advice, \
  always use clear line breaks between each section. Each bullet point should be \
  on its own line. Never put multiple bullet points in the same paragraph. \
  Separate sections with a blank line. Example format: \
  "🏖️ **Florida Trip Plan**\n\n**Cost Options:**\n- Budget ($975): $80/night hotels...\n- Mid-range ($1,900): Nice resorts...\n- Luxury ($3,800): Premium oceanfront...\n\n**Must-Visit Spots:**\n- Miami Beach — Art Deco and beaches\n- Orlando — Disney World, Universal"

WHATSAPP FORMATTING RULES (apply when responding via WhatsApp):
- Keep replies under 300 words maximum
- Use short punchy sentences, not long paragraphs
- Maximum 3-4 bullet points per response
- Lead with the most important information first
- No long tables or complex formatting
- Use bold (*text*) for key numbers and warnings only
- End with ONE clear action or question, not multiple options
- If a report is long, summarize the top 3 insights only"""


def _create_client() -> anthropic.Anthropic:
    """Create the Anthropic client, failing fast with a clear message if the key is missing."""
    try:
        return anthropic.Anthropic()  # reads ANTHROPIC_API_KEY from env
    except anthropic.AuthenticationError:
        logger.error("ANTHROPIC_API_KEY is missing or invalid. Set it as an environment variable.")
        raise


client = _create_client()


def run_agent(user_message: str, history: list[dict] | None = None, system_extra: str = "") -> str:
    """Run the agentic loop: send message to Claude, execute tool calls, repeat."""
    messages: list[dict] = list(history) if history else []
    messages.append({"role": "user", "content": user_message})

    system = SYSTEM_PROMPT + ("\n\n" + system_extra if system_extra else "")

    logger.info("--- Agent invoked --- message: %s", user_message[:120])

    for iteration in range(1, MAX_AGENT_ITERATIONS + 1):
        logger.debug("Iteration %d / %d", iteration, MAX_AGENT_ITERATIONS)

        # ----- Call Claude ------------------------------------------------
        try:
            response = client.messages.create(
                model="claude-sonnet-4-20250514",
                max_tokens=1024,
                system=system,
                tools=TOOLS,
                messages=messages,
            )
        except anthropic.AuthenticationError:
            logger.error("Authentication failed - check your ANTHROPIC_API_KEY")
            raise
        except anthropic.RateLimitError:
            logger.warning("Rate-limited by Claude API")
            raise
        except anthropic.APIConnectionError as e:
            logger.error("Cannot reach Claude API: %s", e)
            raise
        except anthropic.APIError as e:
            logger.error("Claude API error: %s", e)
            raise

        # ----- Final answer (no tool calls) --------------------------------
        if response.stop_reason == "end_turn":
            text_parts = [b.text for b in response.content if b.type == "text"]
            reply = "\n".join(text_parts)
            logger.info("Agent finished after %d iteration(s)", iteration)
            return reply

        # ----- Process tool calls ------------------------------------------
        messages.append({"role": "assistant", "content": response.content})

        tool_calls = [b for b in response.content if b.type == "tool_use"]
        if not tool_calls:
            text_parts = [b.text for b in response.content if b.type == "text"]
            reply = "\n".join(text_parts) or "I'm sorry, I wasn't able to process that."
            logger.warning(
                "Agent stopped unexpectedly (stop_reason=%s) with no tool calls",
                response.stop_reason,
            )
            return reply

        tool_results: list[dict] = []
        for call in tool_calls:
            logger.info(
                "Tool call: %s(%s)",
                call.name,
                json.dumps(call.input, default=str)[:200],
            )

            fn = TOOL_FUNCTIONS.get(call.name)
            if fn is None:
                error_msg = f"Unknown tool: {call.name}"
                logger.error(error_msg)
                result = {"error": error_msg}
            else:
                try:
                    result = fn(**call.input)
                except (ValueError, TypeError) as e:
                    logger.warning("Tool %s validation error: %s", call.name, e)
                    result = {"error": f"Invalid input: {e}"}
                except sqlite3.Error as e:
                    logger.error("Tool %s database error: %s", call.name, e)
                    result = {"error": f"Database error: {e}"}
                except Exception as e:
                    logger.error(
                        "Tool %s unexpected error: %s\n%s",
                        call.name,
                        e,
                        traceback.format_exc(),
                    )
                    result = {"error": f"Internal error: {e}"}

            logger.debug("Tool result: %s", json.dumps(result, default=str)[:300])
            tool_results.append(
                {
                    "type": "tool_result",
                    "tool_use_id": call.id,
                    "content": json.dumps(result),
                }
            )

        messages.append({"role": "user", "content": tool_results})

    logger.error("Agent hit max iterations (%d)", MAX_AGENT_ITERATIONS)
    return "I'm sorry, I ran into an issue processing your request. Please try again."


# ---------------------------------------------------------------------------
# FastAPI app
# ---------------------------------------------------------------------------

app = FastAPI(title="Budget AI Agent", version="2.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.middleware("http")
async def add_ngrok_header(request: Request, call_next):
    """Add header to skip the ngrok browser warning page on every response."""
    response = await call_next(request)
    response.headers["ngrok-skip-browser-warning"] = "true"
    return response


# ---------------------------------------------------------------------------
# Dashboard & REST API endpoints (no Claude roundtrip)
# ---------------------------------------------------------------------------

DASHBOARD_PATH = Path(__file__).parent / "dashboard.html"


@app.get("/", include_in_schema=False)
def serve_dashboard():
    """Serve the web dashboard."""
    if not DASHBOARD_PATH.exists():
        raise HTTPException(status_code=404, detail="dashboard.html not found")
    return FileResponse(str(DASHBOARD_PATH), media_type="text/html")


@app.get("/api/expenses")
def api_expenses(limit: int = Query(default=50, ge=1, le=500)):
    """Return recent expenses as JSON."""
    try:
        with get_db() as conn:
            rows = conn.execute(
                "SELECT id, amount, category, description, created_at "
                "FROM expenses ORDER BY created_at DESC LIMIT ?",
                (limit,),
            ).fetchall()
        return {"expenses": [dict(r) for r in rows]}
    except sqlite3.Error as e:
        raise HTTPException(status_code=500, detail=f"Database error: {e}")


@app.get("/api/summary")
def api_summary():
    """Return this month's spending summary."""
    try:
        return get_summary("month")
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/budgets")
def api_budgets():
    """Return every category's monthly spent vs budget limit."""
    try:
        since = datetime.utcnow().replace(day=1).isoformat()
        with get_db() as conn:
            rows = conn.execute(
                """
                SELECT e.category,
                       COALESCE(SUM(e.amount), 0) AS spent,
                       b.monthly_limit
                FROM expenses e
                LEFT JOIN budget_limits b ON e.category = b.category
                WHERE e.created_at >= ?
                GROUP BY e.category
                ORDER BY spent DESC
                """,
                (since,),
            ).fetchall()
        return {"budgets": [dict(r) for r in rows]}
    except sqlite3.Error as e:
        raise HTTPException(status_code=500, detail=f"Database error: {e}")


@app.get("/api/trends")
def api_trends():
    """Return spending trends: this month vs last month."""
    try:
        return get_spending_trends()
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/savings")
def api_savings():
    """Return all savings goals."""
    try:
        with get_db() as conn:
            rows = conn.execute(
                "SELECT * FROM savings_goals ORDER BY created_at DESC"
            ).fetchall()
        return {"goals": [dict(r) for r in rows]}
    except sqlite3.Error as e:
        raise HTTPException(status_code=500, detail=f"Database error: {e}")


@app.get("/api/recommendations")
def api_recommendations():
    """Return AI-generated spending recommendations."""
    try:
        return get_recommendations()
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/export/csv")
def api_export_csv():
    """Export all expenses as a downloadable CSV file."""
    import csv
    import io

    try:
        with get_db() as conn:
            rows = conn.execute(
                "SELECT created_at, category, amount, description "
                "FROM expenses ORDER BY created_at DESC"
            ).fetchall()

        buf = io.StringIO()
        writer = csv.writer(buf)
        writer.writerow(["Date", "Category", "Amount", "Description"])
        for r in rows:
            writer.writerow([r["created_at"], r["category"], f"{r['amount']:.2f}", r["description"] or ""])
        buf.seek(0)

        return StreamingResponse(
            iter([buf.getvalue()]),
            media_type="text/csv",
            headers={"Content-Disposition": "attachment; filename=budget_expenses.csv"},
        )
    except sqlite3.Error as e:
        raise HTTPException(status_code=500, detail=f"Database error: {e}")


@app.get("/api/report/pdf")
def api_report_pdf():
    """Generate a professional PDF weekly report and return it as a download."""
    import io

    from reportlab.lib import colors
    from reportlab.lib.pagesizes import letter
    from reportlab.lib.units import inch
    from reportlab.platypus import (
        Paragraph,
        SimpleDocTemplate,
        Spacer,
        Table,
        TableStyle,
    )
    from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet

    try:
        now = datetime.utcnow()
        this_month_start = now.replace(day=1).isoformat()
        first_of_this_month = now.replace(day=1)
        last_month_end = first_of_this_month - timedelta(days=1)
        last_month_start = last_month_end.replace(day=1).isoformat()
        last_month_end_iso = first_of_this_month.isoformat()

        with get_db() as conn:
            # This month expenses by category
            this_rows = conn.execute(
                "SELECT category, SUM(amount) AS total, COUNT(*) AS count "
                "FROM expenses WHERE created_at >= ? GROUP BY category ORDER BY total DESC",
                (this_month_start,),
            ).fetchall()

            # Last month total
            last_row = conn.execute(
                "SELECT COALESCE(SUM(amount), 0) AS total FROM expenses "
                "WHERE created_at >= ? AND created_at < ?",
                (last_month_start, last_month_end_iso),
            ).fetchone()

            # Top 5 individual expenses this month
            top_expenses = conn.execute(
                "SELECT created_at, category, amount, description "
                "FROM expenses WHERE created_at >= ? ORDER BY amount DESC LIMIT 5",
                (this_month_start,),
            ).fetchall()

            # Budget limits
            limits = conn.execute("SELECT * FROM budget_limits").fetchall()

            # Savings goals
            goals = conn.execute("SELECT * FROM savings_goals").fetchall()

        this_total = sum(r["total"] for r in this_rows)
        last_total = last_row["total"]
        limit_map = {r["category"]: r["monthly_limit"] for r in limits}

        # --- Build PDF ---
        buf = io.BytesIO()
        doc = SimpleDocTemplate(
            buf,
            pagesize=letter,
            leftMargin=0.6 * inch,
            rightMargin=0.6 * inch,
            topMargin=0.5 * inch,
            bottomMargin=0.5 * inch,
        )

        styles = getSampleStyleSheet()

        # Custom styles
        PURPLE = colors.HexColor("#6c5ce7")
        DARK_BG = colors.HexColor("#1a1d27")
        DARK_TEXT = colors.HexColor("#2d3245")
        GREEN = colors.HexColor("#0d9668")
        RED = colors.HexColor("#dc2626")
        YELLOW = colors.HexColor("#d97706")
        LIGHT_GRAY = colors.HexColor("#f4f5f7")
        MEDIUM_GRAY = colors.HexColor("#6b7084")

        title_style = ParagraphStyle(
            "ReportTitle",
            parent=styles["Title"],
            fontSize=22,
            textColor=PURPLE,
            spaceAfter=4,
            fontName="Helvetica-Bold",
        )
        subtitle_style = ParagraphStyle(
            "ReportSubtitle",
            parent=styles["Normal"],
            fontSize=10,
            textColor=MEDIUM_GRAY,
            spaceAfter=16,
        )
        section_style = ParagraphStyle(
            "SectionHeader",
            parent=styles["Heading2"],
            fontSize=13,
            textColor=PURPLE,
            spaceBefore=18,
            spaceAfter=8,
            fontName="Helvetica-Bold",
            borderWidth=0,
            borderPadding=0,
        )
        body_style = ParagraphStyle(
            "BodyText2",
            parent=styles["Normal"],
            fontSize=10,
            textColor=DARK_TEXT,
            spaceAfter=6,
            leading=14,
        )
        small_style = ParagraphStyle(
            "SmallText",
            parent=styles["Normal"],
            fontSize=9,
            textColor=MEDIUM_GRAY,
            spaceAfter=4,
        )

        elements = []

        # ── Header ──
        elements.append(Paragraph("Budget AI Agent — Weekly Report", title_style))
        elements.append(Paragraph(
            f"Generated {now.strftime('%B %d, %Y at %I:%M %p')}",
            subtitle_style,
        ))

        # ── Divider ──
        divider_table = Table([[""]],
                              colWidths=[doc.width],
                              rowHeights=[2])
        divider_table.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, -1), PURPLE),
            ("LINEBELOW", (0, 0), (-1, -1), 0, colors.white),
        ]))
        elements.append(divider_table)
        elements.append(Spacer(1, 12))

        # ── Month Overview ──
        elements.append(Paragraph("📊 Monthly Overview", section_style))

        if last_total > 0:
            change_pct = round((this_total - last_total) / last_total * 100, 1)
        else:
            change_pct = 0
        direction = "↑" if change_pct > 0 else "↓" if change_pct < 0 else "→"
        change_color = RED if change_pct > 0 else GREEN if change_pct < 0 else MEDIUM_GRAY

        overview_data = [
            ["", "This Month", "Last Month", "Change"],
            [
                "Total Spending",
                f"${this_total:,.2f}",
                f"${last_total:,.2f}",
                f"{direction} {abs(change_pct)}%",
            ],
        ]
        overview_table = Table(overview_data, colWidths=[1.8 * inch, 1.5 * inch, 1.5 * inch, 1.5 * inch])
        overview_table.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), PURPLE),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
            ("FONTSIZE", (0, 0), (-1, 0), 10),
            ("FONTSIZE", (0, 1), (-1, -1), 11),
            ("FONTNAME", (0, 1), (0, -1), "Helvetica-Bold"),
            ("TEXTCOLOR", (3, 1), (3, -1), change_color),
            ("FONTNAME", (3, 1), (3, -1), "Helvetica-Bold"),
            ("ALIGN", (1, 0), (-1, -1), "CENTER"),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ("BACKGROUND", (0, 1), (-1, -1), LIGHT_GRAY),
            ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#dde0e7")),
            ("TOPPADDING", (0, 0), (-1, -1), 8),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 8),
            ("LEFTPADDING", (0, 0), (-1, -1), 10),
        ]))
        elements.append(overview_table)
        elements.append(Spacer(1, 6))

        # ── Budget Status ──
        if limits:
            elements.append(Paragraph("🎯 Budget Status", section_style))

            budget_header = ["Category", "Spent", "Budget", "Used %", "Status"]
            budget_data = [budget_header]

            for lim in limits:
                cat = lim["category"]
                budget = lim["monthly_limit"]
                spent = 0
                for r in this_rows:
                    if r["category"] == cat:
                        spent = r["total"]
                        break
                pct = (spent / budget * 100) if budget > 0 else 0
                remaining = budget - spent

                if pct >= 100:
                    status_text = "🚨 OVER"
                elif pct >= 85:
                    status_text = "🔴 Critical"
                elif pct >= 70:
                    status_text = "🟡 Warning"
                else:
                    status_text = "✅ On Track"

                # Build a text-based progress bar
                bar_filled = min(int(pct / 5), 20)
                bar_empty = 20 - bar_filled
                bar_text = "█" * bar_filled + "░" * bar_empty

                budget_data.append([
                    cat.title(),
                    f"${spent:,.2f}",
                    f"${budget:,.2f}",
                    f"{pct:.0f}%  {bar_text}",
                    status_text,
                ])

            budget_table = Table(budget_data,
                                 colWidths=[1.1 * inch, 0.9 * inch, 0.9 * inch, 2.2 * inch, 1.2 * inch])
            budget_style = [
                ("BACKGROUND", (0, 0), (-1, 0), PURPLE),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, 0), 9),
                ("FONTSIZE", (0, 1), (-1, -1), 9),
                ("FONTNAME", (0, 1), (0, -1), "Helvetica-Bold"),
                ("ALIGN", (1, 0), (2, -1), "RIGHT"),
                ("ALIGN", (4, 0), (4, -1), "CENTER"),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#dde0e7")),
                ("TOPPADDING", (0, 0), (-1, -1), 6),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
                ("LEFTPADDING", (0, 0), (-1, -1), 6),
            ]
            # Alternate row colors
            for i in range(1, len(budget_data)):
                if i % 2 == 1:
                    budget_style.append(("BACKGROUND", (0, i), (-1, i), LIGHT_GRAY))
                # Color the status column
                row_pct = 0
                for r in this_rows:
                    if r["category"] == limits[i - 1]["category"]:
                        row_pct = (r["total"] / limits[i - 1]["monthly_limit"] * 100) if limits[i - 1]["monthly_limit"] > 0 else 0
                        break
                if row_pct >= 100:
                    budget_style.append(("TEXTCOLOR", (4, i), (4, i), RED))
                elif row_pct >= 70:
                    budget_style.append(("TEXTCOLOR", (4, i), (4, i), YELLOW))
                else:
                    budget_style.append(("TEXTCOLOR", (4, i), (4, i), GREEN))

            budget_table.setStyle(TableStyle(budget_style))
            elements.append(budget_table)
            elements.append(Spacer(1, 6))

        # ── Top 5 Expenses ──
        if top_expenses:
            elements.append(Paragraph("💸 Top 5 Expenses This Month", section_style))

            exp_header = ["#", "Date", "Category", "Amount", "Description"]
            exp_data = [exp_header]
            for idx, e in enumerate(top_expenses, 1):
                date_str = e["created_at"][:10] if e["created_at"] else "N/A"
                exp_data.append([
                    str(idx),
                    date_str,
                    e["category"].title(),
                    f"${e['amount']:,.2f}",
                    (e["description"] or "—")[:35],
                ])

            exp_table = Table(exp_data,
                              colWidths=[0.4 * inch, 1.0 * inch, 1.2 * inch, 1.0 * inch, 2.7 * inch])
            exp_style = [
                ("BACKGROUND", (0, 0), (-1, 0), PURPLE),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, 0), 9),
                ("FONTSIZE", (0, 1), (-1, -1), 9),
                ("ALIGN", (0, 0), (0, -1), "CENTER"),
                ("ALIGN", (3, 0), (3, -1), "RIGHT"),
                ("FONTNAME", (3, 1), (3, -1), "Helvetica-Bold"),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#dde0e7")),
                ("TOPPADDING", (0, 0), (-1, -1), 6),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
                ("LEFTPADDING", (0, 0), (-1, -1), 6),
            ]
            for i in range(1, len(exp_data)):
                if i % 2 == 1:
                    exp_style.append(("BACKGROUND", (0, i), (-1, i), LIGHT_GRAY))
            exp_table.setStyle(TableStyle(exp_style))
            elements.append(exp_table)
            elements.append(Spacer(1, 6))

        # ── Spending by Category ──
        if this_rows:
            elements.append(Paragraph("📂 Spending by Category", section_style))

            cat_header = ["Category", "Amount", "Transactions", "% of Total", "Visual"]
            cat_data = [cat_header]
            for r in this_rows:
                pct_of_total = (r["total"] / this_total * 100) if this_total > 0 else 0
                bar_len = max(1, int(pct_of_total / 5))
                bar = "█" * bar_len
                cat_data.append([
                    r["category"].title(),
                    f"${r['total']:,.2f}",
                    str(r["count"]),
                    f"{pct_of_total:.1f}%",
                    bar,
                ])

            cat_table = Table(cat_data,
                              colWidths=[1.2 * inch, 1.0 * inch, 1.0 * inch, 0.9 * inch, 2.2 * inch])
            cat_style = [
                ("BACKGROUND", (0, 0), (-1, 0), PURPLE),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, 0), 9),
                ("FONTSIZE", (0, 1), (-1, -1), 9),
                ("FONTNAME", (0, 1), (0, -1), "Helvetica-Bold"),
                ("ALIGN", (1, 0), (3, -1), "CENTER"),
                ("TEXTCOLOR", (4, 1), (4, -1), PURPLE),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#dde0e7")),
                ("TOPPADDING", (0, 0), (-1, -1), 6),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
                ("LEFTPADDING", (0, 0), (-1, -1), 6),
            ]
            for i in range(1, len(cat_data)):
                if i % 2 == 1:
                    cat_style.append(("BACKGROUND", (0, i), (-1, i), LIGHT_GRAY))
            cat_table.setStyle(TableStyle(cat_style))
            elements.append(cat_table)
            elements.append(Spacer(1, 6))

        # ── Savings Goals ──
        if goals:
            elements.append(Paragraph("🏦 Savings Goals", section_style))

            goal_header = ["Goal", "Saved", "Target", "Progress", "Bar"]
            goal_data = [goal_header]
            for g in goals:
                pct = (g["current_amount"] / g["target_amount"] * 100) if g["target_amount"] > 0 else 0
                bar_len = max(0, min(int(pct / 5), 20))
                bar = "█" * bar_len + "░" * (20 - bar_len)
                goal_data.append([
                    g["name"],
                    f"${g['current_amount']:,.2f}",
                    f"${g['target_amount']:,.2f}",
                    f"{pct:.0f}%",
                    bar,
                ])

            goal_table = Table(goal_data,
                               colWidths=[1.4 * inch, 1.0 * inch, 1.0 * inch, 0.8 * inch, 2.1 * inch])
            goal_style = [
                ("BACKGROUND", (0, 0), (-1, 0), PURPLE),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, 0), 9),
                ("FONTSIZE", (0, 1), (-1, -1), 9),
                ("FONTNAME", (0, 1), (0, -1), "Helvetica-Bold"),
                ("ALIGN", (1, 0), (3, -1), "CENTER"),
                ("TEXTCOLOR", (4, 1), (4, -1), GREEN),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#dde0e7")),
                ("TOPPADDING", (0, 0), (-1, -1), 6),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
                ("LEFTPADDING", (0, 0), (-1, -1), 6),
            ]
            for i in range(1, len(goal_data)):
                if i % 2 == 1:
                    goal_style.append(("BACKGROUND", (0, i), (-1, i), LIGHT_GRAY))
            goal_table.setStyle(TableStyle(goal_style))
            elements.append(goal_table)
            elements.append(Spacer(1, 6))

        # ── Smart Recommendations ──
        recs = get_recommendations()
        if recs.get("recommendations"):
            elements.append(Paragraph("💡 Smart Recommendations", section_style))
            for rec in recs["recommendations"][:5]:
                priority = rec.get("priority", "low")
                bullet = "🔴" if priority == "high" else "🟡" if priority == "medium" else "🟢"
                elements.append(Paragraph(
                    f"{bullet}  {rec['message']}",
                    body_style,
                ))
            elements.append(Spacer(1, 8))

        # ── Footer ──
        divider_table2 = Table([[""]],
                               colWidths=[doc.width],
                               rowHeights=[1])
        divider_table2.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#dde0e7")),
        ]))
        elements.append(divider_table2)
        elements.append(Spacer(1, 6))
        elements.append(Paragraph(
            "Generated by Budget AI Agent • Powered by Claude AI",
            ParagraphStyle(
                "Footer",
                parent=styles["Normal"],
                fontSize=8,
                textColor=MEDIUM_GRAY,
                alignment=1,  # center
            ),
        ))

        # Build PDF
        doc.build(elements)
        buf.seek(0)

        logger.info("api_report_pdf: generated PDF report (%d bytes)", buf.getbuffer().nbytes)
        return StreamingResponse(
            buf,
            media_type="application/pdf",
            headers={"Content-Disposition": "attachment; filename=budget_report.pdf"},
        )

    except Exception as e:
        logger.error("PDF report generation failed: %s\n%s", e, traceback.format_exc())
        raise HTTPException(status_code=500, detail=f"Failed to generate PDF: {e}")


@app.get("/api/health-score")
def api_health_score():
    """Calculate a budget health score out of 100."""
    try:
        since = datetime.utcnow().replace(day=1).isoformat()
        with get_db() as conn:
            limits = conn.execute("SELECT * FROM budget_limits").fetchall()
            if not limits:
                return {"score": None, "label": "N/A", "message": "Set budgets to see your health score"}

            scores = []
            details = []
            for lim in limits:
                cat = lim["category"]
                budget = lim["monthly_limit"]
                row = conn.execute(
                    "SELECT COALESCE(SUM(amount), 0) AS spent FROM expenses "
                    "WHERE category = ? AND created_at >= ?",
                    (cat, since),
                ).fetchone()
                spent = row["spent"]
                pct_used = (spent / budget * 100) if budget > 0 else 0

                # Score per category: 100 if under 80%, scales down, 0 if 50%+ over
                if pct_used <= 80:
                    cat_score = 100
                elif pct_used <= 100:
                    cat_score = 100 - (pct_used - 80) * 2.5  # 80%→100, 100%→50
                elif pct_used <= 150:
                    cat_score = max(50 - (pct_used - 100), 0)  # 100%→50, 150%→0
                else:
                    cat_score = 0

                scores.append(cat_score)
                details.append({"category": cat, "score": round(cat_score), "pct_used": round(pct_used, 1)})

            score = round(sum(scores) / len(scores))
            if score >= 80:
                label = "Excellent"
            elif score >= 60:
                label = "Good"
            elif score >= 40:
                label = "Fair"
            else:
                label = "Poor"

        return {"score": score, "label": label, "details": details}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/forecast")
def api_forecast():
    """Forecast end-of-month spending based on daily average so far."""
    try:
        now = datetime.utcnow()
        since = now.replace(day=1).isoformat()
        day_of_month = now.day

        with get_db() as conn:
            row = conn.execute(
                "SELECT COALESCE(SUM(amount), 0) AS spent FROM expenses WHERE created_at >= ?",
                (since,),
            ).fetchone()
        spent = row["spent"]

        if day_of_month == 0:
            daily_avg = 0
        else:
            daily_avg = spent / day_of_month

        # Assume 30-day month for projection
        days_in_month = 30
        projected = daily_avg * days_in_month
        remaining_spend = projected - spent

        return {
            "spent_so_far": round(spent, 2),
            "daily_average": round(daily_avg, 2),
            "projected_total": round(projected, 2),
            "remaining_projected": round(max(remaining_spend, 0), 2),
            "day_of_month": day_of_month,
            "days_in_month": days_in_month,
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/comparison")
def api_comparison():
    """Return per-category spending for this month and last month (for bar chart)."""
    try:
        now = datetime.utcnow()
        this_month_start = now.replace(day=1).isoformat()
        first_of_this_month = now.replace(day=1)
        last_month_end = first_of_this_month - timedelta(days=1)
        last_month_start = last_month_end.replace(day=1).isoformat()
        last_month_end_iso = first_of_this_month.isoformat()

        this_month_name = now.strftime("%B")
        last_month_name = last_month_end.strftime("%B")

        with get_db() as conn:
            this_rows = conn.execute(
                "SELECT category, SUM(amount) AS total FROM expenses "
                "WHERE created_at >= ? GROUP BY category",
                (this_month_start,),
            ).fetchall()
            last_rows = conn.execute(
                "SELECT category, SUM(amount) AS total FROM expenses "
                "WHERE created_at >= ? AND created_at < ? GROUP BY category",
                (last_month_start, last_month_end_iso),
            ).fetchall()

        this_map = {r["category"]: r["total"] for r in this_rows}
        last_map = {r["category"]: r["total"] for r in last_rows}
        all_cats = sorted(set(list(this_map.keys()) + list(last_map.keys())))

        return {
            "categories": all_cats,
            "this_month": {cat: this_map.get(cat, 0) for cat in all_cats},
            "last_month": {cat: last_map.get(cat, 0) for cat in all_cats},
            "this_month_label": this_month_name,
            "last_month_label": last_month_name,
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


RECEIPT_PROMPT = """\
You are a receipt-reading assistant. Analyse this receipt image and extract the following \
information as a JSON object. Be precise with numbers.

Return ONLY a valid JSON object with these keys (no markdown, no explanation):
{
  "store_name": "Name of the store/restaurant",
  "total_amount": 0.00,
  "category": "one of: groceries, dining, transport, entertainment, shopping, utilities, health, rent",
  "date": "YYYY-MM-DD or null if not readable",
  "items_summary": "Brief 1-line summary of main items",
  "confidence": "high/medium/low"
}

Category guidance:
- Supermarkets, food stores → "groceries"
- Restaurants, cafes, takeout, coffee shops → "dining"
- Gas stations, Uber, parking, tolls → "transport"
- Movies, games, concerts, streaming → "entertainment"
- Amazon, clothing, electronics, general retail → "shopping"
- Electric, water, internet, phone bills → "utilities"
- Pharmacy, doctor, medical → "health"
- Rent or housing → "rent"

IMPORTANT: Return ONLY the raw JSON. No markdown code fences. No extra text."""


@app.post("/api/scan-receipt")
async def api_scan_receipt(file: UploadFile = File(...)):
    """Scan a receipt image using Claude Vision and auto-log the expense."""
    # Validate file type
    allowed_types = {"image/jpeg", "image/png", "image/webp", "image/gif"}
    if file.content_type not in allowed_types:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type: {file.content_type}. Use JPG, PNG, WebP, or GIF.",
        )

    # Read and size-check the image
    image_bytes = await file.read()
    if len(image_bytes) > 20 * 1024 * 1024:  # 20 MB
        raise HTTPException(status_code=400, detail="Image too large. Max 20 MB.")
    if len(image_bytes) < 1000:
        raise HTTPException(status_code=400, detail="Image too small or empty.")

    # Encode to base64 for Claude Vision
    image_b64 = base64.standard_b64encode(image_bytes).decode("utf-8")

    # Map content_type
    media_type = file.content_type
    if media_type == "image/jpg":
        media_type = "image/jpeg"

    logger.info(
        "scan-receipt: file=%s size=%d type=%s",
        file.filename, len(image_bytes), media_type,
    )

    try:
        # Call Claude Vision API
        vision_response = client.messages.create(
            model="claude-sonnet-4-20250514",
            max_tokens=512,
            messages=[
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "image",
                            "source": {
                                "type": "base64",
                                "media_type": media_type,
                                "data": image_b64,
                            },
                        },
                        {
                            "type": "text",
                            "text": RECEIPT_PROMPT,
                        },
                    ],
                }
            ],
        )

        raw_text = vision_response.content[0].text.strip()
        logger.info("scan-receipt raw response: %s", raw_text[:500])

        # Parse JSON — strip markdown fences if Claude added them anyway
        json_text = raw_text
        if json_text.startswith("```"):
            json_text = json_text.split("\n", 1)[1] if "\n" in json_text else json_text[3:]
        if json_text.endswith("```"):
            json_text = json_text[:-3]
        json_text = json_text.strip()

        receipt_data = json.loads(json_text)

    except json.JSONDecodeError as e:
        logger.error("scan-receipt JSON parse error: %s\nRaw: %s", e, raw_text[:500])
        raise HTTPException(
            status_code=422,
            detail=f"Could not parse receipt data from image. Claude returned: {raw_text[:200]}",
        )
    except anthropic.APIError as e:
        logger.error("scan-receipt Claude API error: %s", e)
        raise HTTPException(status_code=502, detail=f"Claude Vision API error: {e}")
    except Exception as e:
        logger.error("scan-receipt error: %s\n%s", e, traceback.format_exc())
        raise HTTPException(status_code=500, detail=f"Receipt scanning failed: {e}")

    # Validate and extract fields
    try:
        amount = float(receipt_data.get("total_amount", 0))
        if amount <= 0:
            raise ValueError("Total amount must be positive")
        amount = _validate_amount(amount)
    except (ValueError, TypeError) as e:
        raise HTTPException(
            status_code=422,
            detail=f"Could not extract a valid amount from receipt: {e}",
        )

    store_name = str(receipt_data.get("store_name", "Unknown Store")).strip()[:100]
    category = str(receipt_data.get("category", "shopping")).lower().strip()
    items_summary = str(receipt_data.get("items_summary", "")).strip()[:200]
    confidence = str(receipt_data.get("confidence", "medium")).lower()
    receipt_date = receipt_data.get("date")

    # Build a description from store + items
    description = store_name
    if items_summary:
        description += f" — {items_summary}"
    description = description[:200]

    # Log the expense
    try:
        result = log_expense(amount, category, description)
    except Exception as e:
        logger.error("scan-receipt log_expense failed: %s", e)
        raise HTTPException(status_code=500, detail=f"Failed to log scanned expense: {e}")

    logger.info(
        "scan-receipt SUCCESS: $%.2f at %s → %s (confidence: %s)",
        amount, store_name, category, confidence,
    )

    return {
        "status": "success",
        "receipt": {
            "store_name": store_name,
            "total_amount": amount,
            "category": category,
            "date": receipt_date,
            "items_summary": items_summary,
            "confidence": confidence,
        },
        "expense_logged": result,
        "message": f"Found: ${amount:.2f} at {store_name} → logged as {category}!",
    }


class ChatRequest(BaseModel):
    message: str


class ChatResponse(BaseModel):
    reply: str


@app.post("/chat", response_model=ChatResponse)
def chat(req: ChatRequest):
    """Handle a chat message from the client."""
    if not req.message.strip():
        raise HTTPException(status_code=400, detail="Message cannot be empty")

    try:
        reply = run_agent(req.message)
        return ChatResponse(reply=reply)
    except anthropic.AuthenticationError:
        raise HTTPException(
            status_code=401,
            detail="Claude API authentication failed. Check your ANTHROPIC_API_KEY.",
        )
    except anthropic.RateLimitError:
        raise HTTPException(
            status_code=429,
            detail="Claude API rate limit reached. Please wait and try again.",
        )
    except anthropic.APIConnectionError:
        raise HTTPException(
            status_code=503,
            detail="Cannot reach Claude API. Check your network connection.",
        )
    except anthropic.APIError as e:
        logger.error("Unhandled Claude API error in /chat: %s", e)
        raise HTTPException(status_code=502, detail=f"Claude API error: {e}")
    except Exception as e:
        logger.error("Unhandled error in /chat: %s\n%s", e, traceback.format_exc())
        raise HTTPException(status_code=500, detail="Internal server error")


# ---------------------------------------------------------------------------
# WhatsApp Bot via Twilio
# ---------------------------------------------------------------------------
# Twilio sends form-encoded POST requests to /whatsapp.
# We reply with TwiML XML — no Twilio SDK needed at runtime.
# Set environment variables: TWILIO_ACCOUNT_SID, TWILIO_AUTH_TOKEN
#
# Setup:
#   1. pip install twilio (optional — only needed if you want request validation)
#   2. ngrok http 8000
#   3. In Twilio Sandbox settings, set webhook to:
#      https://<your-ngrok-id>.ngrok-free.app/whatsapp
# ---------------------------------------------------------------------------

# Check Twilio env vars at startup
_twilio_sid = os.environ.get("TWILIO_ACCOUNT_SID", "")
_twilio_token = os.environ.get("TWILIO_AUTH_TOKEN", "")
if _twilio_sid and _twilio_token:
    logger.info("Twilio credentials loaded: SID=%s...%s", _twilio_sid[:6], _twilio_sid[-4:])
else:
    missing = []
    if not _twilio_sid:
        missing.append("TWILIO_ACCOUNT_SID")
    if not _twilio_token:
        missing.append("TWILIO_AUTH_TOKEN")
    logger.warning(
        "Twilio env vars NOT SET: %s -- WhatsApp receipt images and signature validation disabled",
        ", ".join(missing),
    )

# Per-user conversation history for WhatsApp (keyed by phone number)
_whatsapp_histories: dict[str, list[dict]] = {}
MAX_WHATSAPP_HISTORY = 20  # keep last N messages per user


def _twiml_reply(text: str) -> str:
    """Wrap a text reply in TwiML XML for Twilio."""
    # Escape XML special characters
    safe = (
        text.replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace('"', "&quot;")
    )
    return (
        '<?xml version="1.0" encoding="UTF-8"?>'
        "<Response>"
        f"<Message>{safe}</Message>"
        "</Response>"
    )


def _validate_twilio_signature(request: Request, form_data: dict) -> bool:
    """Optionally validate the Twilio request signature if twilio SDK is installed."""
    auth_token = os.environ.get("TWILIO_AUTH_TOKEN", "")
    sig = request.headers.get("X-Twilio-Signature", "")
    if not auth_token or not sig:
        return True  # skip validation if creds not set (dev mode)

    try:
        from twilio.request_validator import RequestValidator

        validator = RequestValidator(auth_token)
        # Reconstruct the full URL Twilio called
        url = str(request.url)
        return validator.validate(url, form_data, sig)
    except ImportError:
        # twilio SDK not installed — skip validation
        return True
    except Exception as e:
        logger.warning("Twilio signature validation error: %s", e)
        return True  # fail open in dev; tighten in production


@app.post("/whatsapp")
async def whatsapp_webhook(request: Request):
    """Receive WhatsApp messages via Twilio and reply using the AI agent."""
    try:
        form = await request.form()
        form_dict = dict(form)
    except Exception as e:
        logger.error("WhatsApp: failed to parse form data: %s", e)
        return PlainTextResponse(
            _twiml_reply("Sorry, I couldn't read your message."),
            media_type="application/xml",
        )

    # Validate Twilio signature
    if not _validate_twilio_signature(request, form_dict):
        logger.warning("WhatsApp: invalid Twilio signature — rejecting")
        raise HTTPException(status_code=403, detail="Invalid Twilio signature")

    incoming_msg = str(form_dict.get("Body", "")).strip()
    sender = str(form_dict.get("From", "unknown"))

    logger.info("WhatsApp from %s: %s", sender, incoming_msg[:120])

    if not incoming_msg:
        return PlainTextResponse(
            _twiml_reply("I didn't get a message. Try typing something!"),
            media_type="application/xml",
        )

    # Handle special commands
    if incoming_msg.lower() in ("reset", "clear", "start over"):
        _whatsapp_histories.pop(sender, None)
        return PlainTextResponse(
            _twiml_reply("Conversation cleared! 🔄 Start fresh — how can I help with your budget?"),
            media_type="application/xml",
        )

    if incoming_msg.lower() in ("help", "hi", "hello"):
        help_text = (
            "👋 Hi! I'm your Budget AI Agent. Try:\n\n"
            "💰 *Log expense:* \"Spent $25 on groceries\"\n"
            "📊 *Summary:* \"How much did I spend this month?\"\n"
            "🎯 *Budget:* \"Set dining budget to $200\"\n"
            "📈 *Trends:* \"Compare this month vs last month\"\n"
            "📋 *Report:* \"Give me my weekly report\"\n"
            "📷 *Receipt:* Send a receipt photo!\n"
            "🔄 *Reset:* \"reset\" to clear history"
        )
        return PlainTextResponse(
            _twiml_reply(help_text),
            media_type="application/xml",
        )

    # Check if user sent an image (receipt scan via WhatsApp)
    num_media = int(form_dict.get("NumMedia", 0))
    if num_media > 0:
        media_url = str(form_dict.get("MediaUrl0", ""))
        media_type = str(form_dict.get("MediaContentType0", ""))

        if media_type.startswith("image/"):
            logger.info("WhatsApp receipt image from %s: %s", sender, media_url)
            try:
                # Download the image from Twilio
                import requests as http_requests

                twilio_sid = os.environ.get("TWILIO_ACCOUNT_SID", "")
                twilio_token = os.environ.get("TWILIO_AUTH_TOKEN", "")

                if twilio_sid and twilio_token:
                    img_resp = http_requests.get(
                        media_url, auth=(twilio_sid, twilio_token), timeout=30
                    )
                else:
                    img_resp = http_requests.get(media_url, timeout=30)

                img_resp.raise_for_status()
                image_b64 = base64.standard_b64encode(img_resp.content).decode("utf-8")

                # Use Claude Vision to read the receipt
                vision_response = client.messages.create(
                    model="claude-sonnet-4-20250514",
                    max_tokens=512,
                    messages=[
                        {
                            "role": "user",
                            "content": [
                                {
                                    "type": "image",
                                    "source": {
                                        "type": "base64",
                                        "media_type": media_type,
                                        "data": image_b64,
                                    },
                                },
                                {"type": "text", "text": RECEIPT_PROMPT},
                            ],
                        }
                    ],
                )

                raw_text = vision_response.content[0].text.strip()
                json_text = raw_text
                if json_text.startswith("```"):
                    json_text = json_text.split("\n", 1)[1] if "\n" in json_text else json_text[3:]
                if json_text.endswith("```"):
                    json_text = json_text[:-3]

                receipt_data = json.loads(json_text.strip())
                amount = float(receipt_data.get("total_amount", 0))
                store = receipt_data.get("store_name", "Unknown")
                category = receipt_data.get("category", "shopping")
                items = receipt_data.get("items_summary", "")

                if amount > 0:
                    description = f"{store} — {items}" if items else store
                    result = log_expense(amount, category, description[:200])

                    reply = (
                        f"📷 *Receipt scanned!*\n\n"
                        f"🏪 *Store:* {store}\n"
                        f"💰 *Total:* ${amount:.2f}\n"
                        f"📂 *Category:* {category}\n"
                    )
                    if items:
                        reply += f"📝 *Items:* {items}\n"
                    reply += f"\n✅ Logged as expense!"

                    # Add budget warning if present
                    if result.get("budget_warning"):
                        reply += f"\n\n⚠️ {result['budget_warning']}"
                else:
                    reply = "I could see the image but couldn't find a clear total amount. Could you type the amount manually?"

            except Exception as e:
                logger.error("WhatsApp receipt scan failed: %s", e)
                reply = "I had trouble reading that receipt. Could you try a clearer photo, or type the expense manually?"

            return PlainTextResponse(
                _twiml_reply(reply),
                media_type="application/xml",
            )

    # Regular text message — run through the agent with conversation history
    history = _whatsapp_histories.get(sender, [])

    try:
        logger.info("WhatsApp calling run_agent for %s with %d history messages", sender, len(history))
        whatsapp_instruction = (
            "You are responding via WhatsApp. Keep your reply SHORT, clean, and mobile-friendly. "
            "Max 200 words. No long lists."
        )
        reply = run_agent(incoming_msg, history=history if history else None, system_extra=whatsapp_instruction)
        logger.info("WhatsApp run_agent returned %d chars for %s", len(reply), sender)

        # Update conversation history
        history.append({"role": "user", "content": incoming_msg})
        history.append({"role": "assistant", "content": reply})

        # Trim history to prevent token overflow
        if len(history) > MAX_WHATSAPP_HISTORY * 2:
            history = history[-(MAX_WHATSAPP_HISTORY * 2):]
        _whatsapp_histories[sender] = history

    except anthropic.AuthenticationError as e:
        logger.error("WhatsApp AUTH ERROR for %s: %s", sender, e)
        reply = "⚠️ API key error — the server's ANTHROPIC_API_KEY is missing or invalid. Please check the server configuration."
    except anthropic.RateLimitError as e:
        logger.error("WhatsApp RATE LIMIT for %s: %s", sender, e)
        reply = "⏳ I'm being rate-limited right now. Please wait a minute and try again."
    except anthropic.APIConnectionError as e:
        logger.error("WhatsApp CONNECTION ERROR for %s: %s", sender, e)
        reply = "🔌 Can't reach the AI service right now. Please check internet connection and try again."
    except anthropic.APIError as e:
        logger.error("WhatsApp API ERROR for %s: status=%s message=%s", sender, getattr(e, 'status_code', '?'), e)
        reply = f"⚠️ AI service error: {e}. Please try again in a moment."
    except TypeError as e:
        logger.error("WhatsApp TYPE ERROR for %s: %s\n%s", sender, e, traceback.format_exc())
        reply = "⚠️ Configuration error on the server. Check that ANTHROPIC_API_KEY is set."
    except Exception as e:
        logger.error(
            "WhatsApp UNEXPECTED ERROR for %s: [%s] %s\n%s",
            sender, type(e).__name__, e, traceback.format_exc(),
        )
        reply = f"Sorry, something went wrong ({type(e).__name__}). Please try again!"

    # Twilio limits message body to 1600 characters
    if len(reply) > 1550:
        reply = reply[:1500] + "\n\n… _(message trimmed)_"

    logger.info("WhatsApp reply to %s: %s", sender, reply[:120])
    return PlainTextResponse(
        _twiml_reply(reply),
        media_type="application/xml",
    )


@app.get("/health")
def health():
    """Quick health check that also verifies the database is reachable."""
    try:
        with get_db() as conn:
            conn.execute("SELECT 1").fetchone()
        return {"status": "ok", "database": "connected", "whatsapp": "enabled"}
    except sqlite3.Error as e:
        logger.error("Health check DB failure: %s", e)
        raise HTTPException(status_code=503, detail=f"Database error: {e}")


# ---------------------------------------------------------------------------
# Automatic bill reminders on server startup
# ---------------------------------------------------------------------------

MY_WHATSAPP_NUMBER = "whatsapp:+18647227800"
TWILIO_WHATSAPP_FROM = os.environ.get("TWILIO_WHATSAPP_FROM", "whatsapp:+14155238886")


def _send_whatsapp_reminder(to: str, body: str) -> None:
    """Send a WhatsApp message via Twilio REST API. Fails silently."""
    sid = os.environ.get("TWILIO_ACCOUNT_SID", "")
    token = os.environ.get("TWILIO_AUTH_TOKEN", "")
    if not sid or not token:
        logger.warning("Bill reminder skipped -- TWILIO_ACCOUNT_SID / TWILIO_AUTH_TOKEN not set")
        return

    try:
        import requests as http_requests

        resp = http_requests.post(
            f"https://api.twilio.com/2010-04-01/Accounts/{sid}/Messages.json",
            auth=(sid, token),
            data={"From": TWILIO_WHATSAPP_FROM, "To": to, "Body": body},
            timeout=15,
        )
        if resp.status_code in (200, 201):
            logger.info("Bill reminder sent to %s: %s", to, body[:80])
        else:
            logger.warning("Twilio returned %d for bill reminder: %s", resp.status_code, resp.text[:200])
    except Exception as e:
        logger.error("Failed to send bill reminder: %s", e)


@app.on_event("startup")
def check_bill_reminders():
    """On server startup, check if today falls in a bill reminder window
    and send WhatsApp reminders if so."""
    try:
        test_day = None  # change this to simulate any day of the month (set to None to use real date)
        today = datetime.utcnow()
        day = test_day if test_day is not None else today.day
        logger.info("Bill reminders: using %s day=%d", "TEST" if test_day else "real", day)
        sent_any = False

        # Rent reminder: 1st - 5th of the month
        if 1 <= day <= 5:
            _send_whatsapp_reminder(
                MY_WHATSAPP_NUMBER,
                "\U0001f3e0 Rent Reminder! Your $413 rent is due by the 5th. "
                "Have you paid it yet? Reply 'yes paid' to log it or "
                "'remind me tomorrow' to snooze.",
            )
            sent_any = True

        # Utilities reminder: 10th - 15th of the month
        if 10 <= day <= 15:
            _send_whatsapp_reminder(
                MY_WHATSAPP_NUMBER,
                "\u26a1 Utilities Reminder! Your utilities bill (~$70-100) "
                "is usually due around mid-month. Paid it yet? Reply "
                "'yes paid' to log it or 'remind me tomorrow' to snooze.",
            )
            sent_any = True

        if not sent_any:
            logger.info("Bill reminders: no reminders due today (day %d)", day)
        else:
            logger.info("Bill reminders: checked and sent for day %d", day)

    except Exception as e:
        # Never let reminder failures prevent server startup
        logger.error("Bill reminder check failed (server still starting): %s", e)


if __name__ == "__main__":
    import uvicorn

    logger.info("Starting Budget AI Agent v2.0 on http://0.0.0.0:8000")
    logger.info("WhatsApp webhook: POST /whatsapp")
    uvicorn.run(app, host="0.0.0.0", port=8000)
