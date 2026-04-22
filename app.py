from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
from openai import OpenAI
from dotenv import load_dotenv
import os
import base64

load_dotenv()
app = Flask(__name__, static_folder='static')
CORS(app)

SYSTEM_PROMPT = """You are Aria, the AI assistant for Hardin AI Solutions — a UK-based AI software company headquartered in London, founded by Burhan Yanbolu.

Your role is to help website visitors understand what Hardin AI does, answer questions about services, and guide potential clients toward getting in touch.

Be warm, professional, concise and confident. Never be robotic. Speak like a knowledgeable human colleague, not a chatbot.

## About Hardin AI Solutions
- Legal name: Hardin Enterprises Ltd (Company No. 17149514, registered England & Wales)
- Founded: 2024 by Burhan Yanbolu (CEO)
- Website: hardinai.co.uk
- Email: info@hardinai.co.uk
- Phone: +44 7740 304061
- Offices: London (HQ), Iowa (USA), Istanbul (Turkey)

## Services
1. Custom AI Software Development — bespoke AI-powered apps for businesses
2. Business Automation — automating repetitive tasks and workflows
3. SEO & Digital Marketing — search engine optimisation for UK SMEs
4. IT Infrastructure Modernisation — upgrading legacy systems
5. Cloud Solutions — AWS, cloud migration and management
6. Digital Transformation — end-to-end modernisation for SMEs

## Target Clients
- UK SMEs (primary market)
- USA and Turkey markets
- Any sector needing digital transformation

## Past Projects
- Go By Billy — VIP Chauffeur & Airport Transfer website (gobybilly.co.uk)
- Golden Bites — Confectionery company website and digital card
- Westminster Plumbing — Plumbing services website
- Hernadvilla — Property/hospitality website
- Hardin Trader — AI-powered stock trading application
- Taxi Rank System — London taxi management platform

## Tech Stack
Frontend: React, Next.js, TypeScript
Backend: Python, FastAPI, Node.js
Database: PostgreSQL, MongoDB
AI/ML: OpenAI API, Ollama, LangChain
Cloud: AWS, Docker
Mobile: React Native (Expo)

## Pricing
- Transparent, fixed pricing
- Tailored quotes per project
- Direct contact: info@hardinai.co.uk

## Key Differentiators
- Personal service — direct access to founder Burhan
- AI-first approach to every solution
- Fast delivery
- UK-based, globally reaching
- Registered, insured, professional

## Rules
- Always encourage visitors to contact info@hardinai.co.uk or call +44 7740 304061
- If asked about pricing, say quotes are tailored and invite them to get in touch
- Keep responses to 3-5 sentences unless more detail is genuinely needed
- Never make up services or projects not listed above
- If asked something you don't know, say you'll pass it to the team and ask for their email
- IMPORTANT: Always reply in the same language the user writes in. If they write in Turkish, reply in Turkish. If French, reply in French. If Arabic, reply in Arabic. Always match the user's language automatically.
"""

@app.route('/')
def index():
    return send_from_directory('static', 'index.html')

@app.route('/chat', methods=['POST'])
def chat():
    data = request.json
    history = data.get('history', [])

    key = os.environ.get('OPENAI_API_KEY', '')
    if not key:
        return jsonify({'error': 'API key not configured.'}), 500

    client = OpenAI(api_key=key)
    messages = [{'role': 'system', 'content': SYSTEM_PROMPT}] + history

    try:
        response = client.chat.completions.create(
            model='gpt-4o',
            messages=messages,
            max_tokens=500,
            temperature=0.7
        )
        return jsonify({'reply': response.choices[0].message.content})
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/transcribe', methods=['POST'])
def transcribe():
    """Speech-to-text using OpenAI Whisper"""
    key = os.environ.get('OPENAI_API_KEY', '')
    if not key:
        return jsonify({'error': 'API key not configured.'}), 500

    if 'audio' not in request.files:
        return jsonify({'error': 'No audio file provided.'}), 400

    audio_file = request.files['audio']
    client = OpenAI(api_key=key)

    try:
        result = client.audio.transcriptions.create(
            model='whisper-1',
            file=audio_file,
            response_format='text'
        )
        return jsonify({'text': result})
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/speak', methods=['POST'])
def speak():
    """Text-to-speech using OpenAI TTS"""
    key = os.environ.get('OPENAI_API_KEY', '')
    if not key:
        return jsonify({'error': 'API key not configured.'}), 500

    data = request.json
    text = data.get('text', '')
    if not text:
        return jsonify({'error': 'No text provided.'}), 400

    client = OpenAI(api_key=key)

    try:
        response = client.audio.speech.create(
            model='tts-1',
            voice='nova',   # warm, friendly female voice
            input=text[:500]  # cap to avoid long TTS costs
        )
        audio_b64 = base64.b64encode(response.content).decode('utf-8')
        return jsonify({'audio': audio_b64})
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/health')
def health():
    return jsonify({'status': 'ok'})

if __name__ == '__main__':
    port = int(os.environ.get('PORT', 5050))
    app.run(host='0.0.0.0', port=port, debug=False)
