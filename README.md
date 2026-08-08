# 🏥 MEDIS-AI System
**Hospital Information System - Automated Drug Verification Workspace (HIS-DC)**

## Overview
MEDIS-AI is an automated 3-step drug verification system for hospital pharmacies:
1. **Step 1: Packaging OCR Check** (Camera 2.0x, Tesseract.js OCR, Gemini Clinical AI Verification)
2. **Step 2: Pill Counting AI** (Camera 1.6x, Edge Impulse WASM Object Detection `pill-DE`)
3. **Step 3: Envelope QR Code Verification** (jsQR Code Decoder, Envelope Verification)

## Project Structure
- `index.html`: Main Pharmacy Verification Terminal UI
- `app.js`: Core Frontend Application Logic & Automated State Machine
- `server.js`: Node.js Express REST API & Tesseract OCR Server
- `doctor.html`: Prescribing Doctor HIS Portal
- `doctor.js`: Doctor Portal Logic
- `style.css`: Glassmorphism Design Token System & Layouts

## Quick Start
```bash
npm install
node server.js
```
Open `http://localhost:3000` in browser.
