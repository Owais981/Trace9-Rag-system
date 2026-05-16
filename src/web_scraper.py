import requests
from bs4 import BeautifulSoup
import time

class WebScraper:

    def __init__(self):
        self.session = requests.Session()
        self.headers = {
            "User-Agent": "Mozilla/5.0"
        }

    def fetch(self, url: str, timeout=10):
        """Fast single page fetch"""
        try:
            res = self.session.get(
                url,
                headers=self.headers,
                timeout=timeout
            )

            if res.status_code != 200:
                return ""

            soup = BeautifulSoup(res.text, "html.parser")

            # remove scripts
            for script in soup(["script", "style"]):
                script.decompose()

            text = soup.get_text(separator=" ")

            return " ".join(text.split())

        except Exception as e:
            print("Scraper Error:", e)
            return ""