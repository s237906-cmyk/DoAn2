Set-Content -Path .\web_app.py -Value (Get-Clipboard -Raw) -Encoding utf8
git add web_app.py
git commit -m "fix: restore web_app.py with FastAPI app"
git push origin main
