import re

from bs4 import BeautifulSoup, Tag

PYTHON_VERSION = re.compile(r"Python ([\d.]+) documentation")
UTILITY_PAGES = {
    "404.html",
    "search.html",
    "py-modindex.html",
    "contents.html",
    "improve-page.html",
    "improve-page-nojs.html",
}


def clean_article(soup: BeautifulSoup) -> Tag | None:
    article = soup.select_one('[role="main"]')
    if article is not None:
        for element in article.select(".headerlink, .viewcode-link, script, style"):
            element.decompose()
    return article
