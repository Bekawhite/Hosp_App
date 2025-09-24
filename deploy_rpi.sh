
#!/bin/bash
# Raspberry Pi Deployment Script for Health Chatbot

echo "🤖 Deploying Health Chatbot to Raspberry Pi"

# Update system
sudo apt-get update
sudo apt-get upgrade -y

# Install Python and dependencies
sudo apt-get install -y python3 python3-pip python3-venv ffmpeg

# Create virtual environment
python3 -m venv chatbot-env
source chatbot-env/bin/activate

# Install Python packages
pip install --upgrade pip
pip install onnxruntime transformers torch numpy

# Copy your model files to ./models directory
mkdir -p models

echo "✅ Deployment complete!"
echo "💡 Next steps:"
echo "   1. Copy your fine-tuned models to ./models/"
echo "   2. Run: python3 rpi_chatbot.py"
