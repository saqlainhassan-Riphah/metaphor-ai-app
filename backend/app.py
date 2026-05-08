from fastapi import FastAPI
from fastapi.responses import HTMLResponse
from pydantic import BaseModel
from backend.ai_engine import detect_metaphor

app = FastAPI()

class TextInput(BaseModel):
    text: str


# 🟢 REAL HOMEPAGE (USER INTERFACE)
@app.get("/", response_class=HTMLResponse)
def home():
    return """
    <html>
    <head>
        <title>Metaphor AI</title>
        <style>
            body { font-family: Arial; max-width: 800px; margin: auto; padding: 40px; }
            textarea { width: 100%; height: 120px; }
            button { padding: 10px 20px; margin-top: 10px; }
            .box { margin-top: 20px; padding: 15px; background: #f4f4f4; }
        </style>
    </head>

    <body>
        <h1>🧠 Metaphor Detection AI</h1>

        <textarea id="text"></textarea><br>
        <button onclick="analyze()">Analyze</button>

        <div id="result" class="box"></div>

        <script>
        async function analyze() {
            const text = document.getElementById("text").value;

            const res = await fetch("/analyze", {
                method: "POST",
                headers: {"Content-Type": "application/json"},
                body: JSON.stringify({text})
            });

            const data = await res.json();

            document.getElementById("result").innerHTML =
                "<pre>" + JSON.stringify(data, null, 2) + "</pre>";
        }
        </script>
    </body>
    </html>
    """


# 🧠 AI API
@app.post("/analyze")
def analyze(input: TextInput):
    return detect_metaphor(input.text)