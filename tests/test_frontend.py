"""Cheap guards for the plain HTML/JS frontend, which has no browser tests."""

import re
from pathlib import Path

FRONTEND = Path(__file__).resolve().parent.parent / "frontend"


def _html() -> str:
    return (FRONTEND / "index.html").read_text(encoding="utf-8")


def _js() -> str:
    return (FRONTEND / "app.js").read_text(encoding="utf-8")


def test_index_starts_with_doctype_and_has_no_markdown_fences():
    # A stray ```html line before the doctype makes browsers print it as
    # text and fall back to quirks mode.
    html = _html()

    assert html.startswith("<!DOCTYPE html>")
    assert "```" not in html


def test_home_page_is_served_starting_with_the_doctype(client):
    response = client.get("/")

    assert response.status_code == 200
    assert response.text.startswith("<!DOCTYPE html>")


def test_every_element_id_used_by_the_script_exists_in_the_page():
    html_ids = set(re.findall(r'\bid="([^"]+)"', _html()))
    script_ids = set(re.findall(r'getElementById\("([^"]+)"\)', _js()))

    assert script_ids, "expected the script to look up elements by id"
    assert script_ids - html_ids == set()


def test_element_ids_in_the_page_are_unique():
    ids = re.findall(r'\bid="([^"]+)"', _html())

    assert len(ids) == len(set(ids))


def test_list_controls_offer_every_status_and_sort_option():
    html = _html()

    for status in ("Applied", "Interview", "Assessment", "Offer", "Rejected"):
        assert f'<option value="{status}">' in html
    for sort in ("newest", "oldest", "company"):
        assert f'<option value="{sort}">' in html


def test_dashboard_keeps_original_order_with_ai_panel_last_and_collapsed():
    # The AI assistant must not push the main form and list down the page.
    html = _html()

    order = [
        html.index('id="overview"'),
        html.index('id="add-application"'),
        html.index('id="applications"'),
        html.index('id="ai-assistant"'),
    ]

    assert order == sorted(order)
    assert re.search(r'<details id="ai-assistant"(?![^>]*\sopen)[^>]*>', html)


def test_sidebar_links_to_the_ai_assistant():
    assert 'href="#ai-assistant"' in _html()


def test_chat_widget_is_floating_and_closed_by_default():
    html = _html()
    css = (FRONTEND / "style.css").read_text(encoding="utf-8")

    for element_id in ("chat-launcher", "chat-window", "chat-form", "chat-input"):
        assert f'id="{element_id}"' in html

    # Closed until the button is clicked, and outside the page layout.
    assert re.search(r'<section id="chat-window"[^>]*\shidden', html)
    assert re.search(r"\.chat-launcher\s*\{[^}]*position:\s*fixed", css)
    assert re.search(r"\.chat-window\s*\{[^}]*position:\s*fixed", css)
    assert ".chat-window[hidden]" in css


def test_chat_script_calls_the_chat_endpoint_and_uses_text_not_html():
    script = _js()

    assert '"/ai/chat"' in script
    # Replies are written with textContent, never as HTML.
    chat_part = script[script.index("Chat assistant (floating button)"):]
    assert "innerHTML" not in chat_part


def test_chat_replies_use_slow_transitions_and_respect_reduced_motion():
    css = (FRONTEND / "style.css").read_text(encoding="utf-8")
    script = _js()

    # Typing dots, then a word-by-word reveal.
    assert ".chat-bubble.typing" in css
    assert "@keyframes chat-rise" in css
    assert "CHAT_MIN_THINK_MS" in script
    assert "revealReply" in script

    # People who ask for less motion get instant replies and no animation.
    assert "prefers-reduced-motion: reduce" in css
    assert "(prefers-reduced-motion: reduce)" in script
    reduced = css[css.index("@media (prefers-reduced-motion: reduce)"):]
    assert "animation: none" in reduced


def test_screen_readers_wait_for_the_finished_reply():
    script = _js()

    assert 'setAttribute("aria-busy", "true")' in script
    assert 'removeAttribute("aria-busy")' in script
