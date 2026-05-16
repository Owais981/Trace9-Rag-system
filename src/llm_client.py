import requests
import time
import os
import json
from dotenv import load_dotenv

load_dotenv()


class LocalLLMClient:

    def __init__(self,
                 base_url=None,
                 model=None,
                 api_key=None,
                 timeout=60):

        self.base_url = (base_url or os.getenv("LLM_BASE_URL", "http://172.16.1.106:8080")).rstrip("/")
        self.model    = model   or os.getenv("LLM_MODEL",   "llama3.1:8b-instruct-q4_K_M")
        self.api_key  = api_key or os.getenv("LLM_API_KEY", "a52127809bbf661be650abf98f4160b7143810210d750394")
        self.timeout  = timeout
        self.endpoint = f"{self.base_url}/v1/chat/completions"

        print("✓ LLM Ready:", self.model)
        print("✓ Endpoint:", self.endpoint)
        print("✓ API Key:", self.api_key[:10] + "...")

    # ─────────────────────────────────────
    # NORMAL — no streaming
    # ─────────────────────────────────────
    def generate(self, prompt, temperature=0.1, max_tokens=60):

        try:
            headers = {
                "Content-Type": "application/json",
                "X-API-Key":    self.api_key
            }

            payload = {
                "model":       self.model,
                "messages":    [{"role": "user", "content": prompt}],
                "temperature": temperature,
                "max_tokens":  max_tokens,
                "stream":      False
            }

            start    = time.time()
            response = requests.post(
                self.endpoint,
                headers=headers,
                json=payload,
                timeout=self.timeout
            )

            elapsed = time.time() - start
            print(f"📥 Status Code: {response.status_code}")
            print(f"⚡ {elapsed:.2f}s response time")

            response.raise_for_status()
            data = response.json()

            return data["choices"][0]["message"]["content"].strip()

        except requests.exceptions.Timeout:
            return "❌ Timeout: server too slow"

        except requests.exceptions.ConnectionError:
            return "❌ Server not reachable"

        except Exception as e:
            return f"❌ Error: {str(e)}"

    # ─────────────────────────────────────
    # STREAMING — word by word ← naya
    # ─────────────────────────────────────
    def generate_stream(self, prompt, temperature=0.2, max_tokens=200):

        try:
            headers = {
                "Content-Type": "application/json",
                "X-API-Key":    self.api_key
            }

            payload = {
                "model":       self.model,
                "messages":    [{"role": "user", "content": prompt}],
                "temperature": temperature,
                "max_tokens":  max_tokens,
                "stream":      True        # ✅ streaming on
            }

            response = requests.post(
                self.endpoint,
                headers=headers,
                json=payload,
                timeout=self.timeout,
                stream=True                # ✅ requests bhi stream kare
            )

            response.raise_for_status()

            for line in response.iter_lines():
                if not line:
                    continue

                line = line.decode("utf-8")

                if line.startswith("data: "):
                    line = line[6:]        # "data: " hata do

                if line.strip() == "[DONE]":
                    break

                try:
                    chunk = json.loads(line)
                    delta = chunk["choices"][0]["delta"]
                    token = delta.get("content", "")
                    if token:
                        yield token        # ✅ ek ek token yield karo
                except:
                    continue

        except Exception as e:
            yield f"❌ Error: {str(e)}"