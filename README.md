# Budget AI Agent

A personal finance agent built with the Claude API that handles money management through natural language. You type what you want - it figures out what to do.

## What it does

- Log expenses by just describing them ("spent $12 on lunch")
- Scan receipts using Claude Vision and auto-categorize them
- Run what-if scenarios ("what if I cut subscriptions by $50/month")
- Detect recurring charges automatically
- Send proactive budget alerts via WhatsApp (Twilio)
- Generate PDF spending reports and CSV exports

## Dashboard

Real-time web dashboard with dark/light mode, voice input, month-over-month bar charts, and drag-and-drop receipt scanning. Built as a single HTML file.

## Tech Stack

- Python + FastAPI (backend)
- Claude API - 26 function-calling tools + vision
- SQLite (database)
- Chart.js (dashboard charts)
- Twilio (WhatsApp notifications)
- reportlab (PDF generation)

## Files

- budget_agent.py - main agent with all 26 tools
- dashboard.html - frontend dashboard
- client.py - API client
- requirements.txt - dependencies

## Note

Built and shipped solo in February 2026. Worked through real model failures during development including tools called out of sequence and misleading outputs on sparse data.
