# AI-Assisted Lead Qualification System

## Overview
This project implements an automated lead qualification workflow using
Google Forms, Make.com, Google Sheets, and a Python AI enrichment service.

The system normalizes, deduplicates, enriches, and scores inbound leads
in near real-time.

---

## Architecture
- Google Forms: Lead intake
- Google Sheets: Source of truth (CRM-lite)
- Make.com: Orchestration, routing, validation
- Python (Flask): AI enrichment service
- OpenAI API: Lead scoring and summarization

---

## Setup Instructions

### 1. Google Form
- Create form with:
  - Full name
  - Email
  - Company
  - Website (optional)
  - Country
  - Budget
  - Notes
  - Consent to contact (Yes/No)

### 2. Google Sheets
- Link form to sheet
- Add columns:
  - email_normalized
  - lead_id
  - run_id
  - ai_summary
  - ai_score
  - ai_fit
  - ai_recommendation
  - status

### 3. Make.com Scenario
- Watch New Rows
- Normalize fields (lower, trim)
- Validate consent
- Search rows by email
- Router:
  - Update existing lead
  - Create new lead
- Call Python enrichment service
- Update row with AI output

### 4. Python Service
```bash
pip install -r requirements.txt
export OPENAI_API_KEY=your_key_here
python app.py
