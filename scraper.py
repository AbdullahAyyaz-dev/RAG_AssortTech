# scraper.py
import requests
from bs4 import BeautifulSoup
import re
import json
from urllib.parse import urljoin, urlparse
from collections import deque

BASE_URL = "https://assorttech.com"
DOMAIN = urlparse(BASE_URL).netloc
VISITED = set()

def clean_text(text):
    text = re.sub(r'\s+', ' ', text)
    return text.strip()

def valid_link(href):
    if not href:
        return False
    href = href.lower()
    # Skip non-HTML resources
    if any(href.endswith(ext) for ext in [".pdf", ".jpg", ".jpeg", ".png", ".gif", ".zip", ".mp4", ".svg"]):
        return False
    # Only crawl inside the same domain
    parsed = urlparse(href)
    return (not parsed.netloc) or (parsed.netloc == DOMAIN)

def scrape_page(url):
    """Extract readable text and discover internal links."""
    print("Scraping:", url)
    try:
        response = requests.get(url, timeout=10)
        response.raise_for_status()
        soup = BeautifulSoup(response.text, "html.parser")

        # Extract readable text blocks
        content = []
        for tag in soup.find_all(["p", "li", "h1", "h2", "h3"]):
            text = clean_text(tag.get_text())
            if len(text) > 30:
                content.append(text)

        # Collect internal links
        internal_links = set()
        for a in soup.find_all("a", href=True):
            href = a["href"].split("#")[0]  # remove anchors
            full_url = urljoin(url, href)
            if valid_link(full_url) and full_url not in VISITED:
                internal_links.add(full_url)

        return content, internal_links

    except Exception as e:
        print("Error scraping", url, ":", e)
        return [], set()

def crawl(start_url):
    """Recursively crawl all internal pages in the domain."""
    to_visit = deque([start_url])
    all_content = []

    while to_visit:
        current_url = to_visit.popleft()
        if current_url in VISITED:
            continue
        VISITED.add(current_url)

        content, links = scrape_page(current_url)
        all_content.extend(content)

        for link in links:
            if link not in VISITED:
                to_visit.append(link)

    return all_content

def scrape_website():
    print("[+] Starting full crawl of AssortTech website...")
    all_data = crawl(BASE_URL)

    with open("scraped_data.json", "w", encoding="utf-8") as f:
        json.dump(all_data, f, ensure_ascii=False, indent=2)

    print(f"[✓] Scraped {len(all_data)} text chunks from {len(VISITED)} pages.")
    return all_data

if __name__ == "__main__":
    scrape_website()
