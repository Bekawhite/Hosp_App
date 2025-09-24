
# SMS Health Chatbot - Africa's Talking Integration
# Save this as sms_bot.py

import africastalking
import json
import os
from typing import Dict, List

class SMSHealthBot:
    def __init__(self):
        # Initialize Africa's Talking
        self.username = "your_username"  # From Africa's Talking dashboard
        self.api_key = "your_api_key"    # From Africa's Talking dashboard

        africastalking.initialize(self.username, self.api_key)
        self.sms = africastalking.SMS

        # Load knowledge base
        with open('health_knowledge_base.json', 'r') as f:
            self.knowledge_base = json.load(f)

    def find_best_answer(self, question: str, language: str = 'en') -> str:
        """Find the best answer using semantic similarity"""
        # Simple keyword matching (replace with your fine-tuned model)
        question_lower = question.lower()

        for entry in self.knowledge_base:
            if entry['language'] == language:
                # Check for keyword matches
                entry_question_lower = entry['question'].lower()
                if any(word in entry_question_lower for word in question_lower.split()):
                    return entry['answer']

        # Default response
        if language == 'en':
            return "I can help with health questions about HIV, cholera, hygiene, and more. Please ask a specific question."
        else:
            return "Naweza kusaidia kwa maswali ya afya kuhusu UKIMWI, kipindupindu, usafi, na zaidi. Tafadhali uliza swali maalum."

    def process_sms(self, from_number: str, message: str):
        """Process incoming SMS"""
        # Detect language (simple approach)
        swahili_keywords = ['je', 'ni', 'na', 'ya', 'za', 'ku', 'mu']
        language = 'sw' if any(keyword in message.lower() for keyword in swahili_keywords) else 'en'

        # Get answer
        answer = self.find_best_answer(message, language)

        # Send response
        try:
            response = self.sms.send(answer, [from_number])
            print(f"📤 Sent response to {from_number}")
        except Exception as e:
            print(f"❌ Error sending SMS: {e}")

    def start_webhook(self):
        """Start webhook for receiving SMS (Flask example)"""
        from flask import Flask, request, jsonify

        app = Flask(__name__)

        @app.route('/webhook/sms', methods=['POST'])
        def sms_webhook():
            data = request.json
            from_number = data.get('from')
            message = data.get('text', '')

            if from_number and message:
                self.process_sms(from_number, message)
                return jsonify({'status': 'success'})

            return jsonify({'status': 'error', 'message': 'Invalid data'})

        print("🌐 SMS webhook server starting...")
        app.run(host='0.0.0.0', port=5000)

# Usage
if __name__ == "__main__":
    bot = SMSHealthBot()
    bot.start_webhook()
