
from ddgs import DDGS
with DDGS() as ddgs:
    for r in ddgs.text("latest news isro ", max_results=3):
        title = r.get("title", "")
        body = r.get("body", "")
        href = r.get("href", "")
        print(f"{title} - {body} ({href})")
