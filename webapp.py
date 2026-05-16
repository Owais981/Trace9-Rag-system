import requests

r = requests.post(
    'http://172.16.1.106:8080/v1/chat/completions',
    headers={
        'Content-Type': 'application/json',
        'X-API-Key': 'a52127809bbf661be650abf98f4160b7143810210d750394'
    },
    json={
        'model': 'llama3.1:8b-instruct-q4_K_M',
        'messages': [{'role': 'user', 'content': 'hello'}]
    }
)

print('Status:', r.status_code)
print('Response:', r.text[:200])