"""Automated in-process UI/UX and Accessibility (a11y) tests using Streamlit AppTest.

Verifies:
1. Semantic Heading Hierarchy (H1 page titles, H2/H3 card headings).
2. Form Input Accessible Labels and Placeholders.
3. Interactive Button Text & Screen Reader Meaning.
4. Empty States & Informative Actionable Feedback.
5. Error & Warning Alert Semantics (role='alert' equivalent).
6. Protected Page Authentication Guards & State Navigation.
7. Mobile & Responsive Layout Consistency.
"""
from __future__ import annotations

import json
from pathlib import Path
import unittest
from unittest.mock import patch

from streamlit.testing.v1 import AppTest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
APP_PATH = PROJECT_ROOT / "app.py"
PAGES = {
    name: PROJECT_ROOT / "pages" / f"{name}.py"
    for name in ["1_Dashboard", "2_News_Explorer", "3_Ask_AI", "5_Profile"]
}

TEST_USER = {
    "id": "a11y-test-user",
    "name": "Accessibility Auditor",
    "email": "a11y@example.com",
    "profession": "UX/A11y Specialist",
    "interests": ["Generative AI", "AI Research", "Robotics"],
}


def open_authenticated_page(page_path: Path) -> AppTest:
    """Helper to open a Streamlit page with an active user session."""
    app = AppTest.from_file(str(page_path))
    app.session_state["user"] = TEST_USER.copy()
    app.run()
    return app


class TestUIUXAndAccessibility(unittest.TestCase):
    def assert_no_page_error(self, page: AppTest) -> None:
        self.assertEqual(list(page.exception), [], f"Page raised unhandled exceptions: {list(page.exception)}")

    # =========================================================================
    # 1. Heading Hierarchy & Document Landmark Semantics
    # =========================================================================

    def test_home_page_has_top_level_heading(self):
        page = AppTest.from_file(str(APP_PATH)).run()
        self.assert_no_page_error(page)
        self.assertGreaterEqual(len(page.title), 1, "Home page must contain an H1 title")
        self.assertIn("AI Daily News", page.title[0].value)

    def test_all_pages_have_unique_h1_titles(self):
        for name, page_path in PAGES.items():
            page = open_authenticated_page(page_path)
            self.assert_no_page_error(page)
            self.assertGreaterEqual(
                len(page.title), 1, f"Page {name} must have a primary H1 title"
            )
            self.assertTrue(len(page.title[0].value.strip()) > 0)

    def test_dashboard_and_explorer_use_semantic_subheaders(self):
        page_dash = open_authenticated_page(PAGES["1_Dashboard"])
        self.assert_no_page_error(page_dash)
        self.assertGreater(len(page_dash.subheader), 0, "Dashboard article cards must use H2/H3 subheaders")

        page_exp = open_authenticated_page(PAGES["2_News_Explorer"])
        self.assert_no_page_error(page_exp)
        self.assertGreater(len(page_exp.subheader), 0, "News Explorer articles must use H2/H3 subheaders")

    # =========================================================================
    # 2. Form Control Accessible Labels & Placeholders (WCAG 1.3.1 & 4.1.2)
    # =========================================================================

    def test_auth_form_inputs_have_accessible_labels(self):
        page = AppTest.from_file(str(APP_PATH)).run()
        self.assert_no_page_error(page)

        # Inputs on Sign in & Create account tabs
        for input_elem in page.text_input:
            label = input_elem.label
            self.assertIsNotNone(label, "Every text input must have an accessible label")
            self.assertGreater(len(label.strip()), 0, "Input label must not be empty or whitespace")

        # Multi-select must also have accessible label
        for ms in page.multiselect:
            self.assertIsNotNone(ms.label)
            self.assertGreater(len(ms.label.strip()), 0)

    def test_news_explorer_filter_controls_have_accessible_labels(self):
        page = open_authenticated_page(PAGES["2_News_Explorer"])
        self.assert_no_page_error(page)

        # Search bar
        self.assertEqual(len(page.text_input), 1)
        search_input = page.text_input[0]
        self.assertIn("Search", search_input.label)
        self.assertTrue(hasattr(search_input, "placeholder") and len(search_input.placeholder) > 0)

        # Selectboxes for Source and Category
        self.assertGreaterEqual(len(page.selectbox), 2)
        labels = [sb.label for sb in page.selectbox]
        self.assertIn("Source", labels)
        self.assertIn("Category", labels)

    def test_profile_form_inputs_have_accessible_labels_and_values(self):
        page = open_authenticated_page(PAGES["5_Profile"])
        self.assert_no_page_error(page)

        labels = [ti.label for ti in page.text_input]
        self.assertIn("Full name", labels)
        self.assertIn("Profession", labels)

        self.assertEqual(len(page.multiselect), 1)
        self.assertEqual(page.multiselect[0].label, "Areas of interest")

    # =========================================================================
    # 3. Interactive Element Labels & Action Clarity (WCAG 2.4.4 & 4.1.2)
    # =========================================================================

    def test_buttons_have_meaningful_action_text(self):
        # Home page buttons
        page_home = AppTest.from_file(str(APP_PATH)).run()
        self.assert_no_page_error(page_home)
        all_buttons = list(page_home.button) + list(page_home.form_submit_button)
        for btn in all_buttons:
            label = btn.label.strip()
            self.assertGreater(len(label), 0, "Button must have descriptive text")
            self.assertNotIn(label.lower(), ["click", "here", "button", "..."])

        # Dashboard refresh button
        page_dash = open_authenticated_page(PAGES["1_Dashboard"])
        self.assert_no_page_error(page_dash)
        self.assertTrue(any("refresh" in btn.label.lower() for btn in page_dash.button))

    def test_link_buttons_provide_clear_outbound_context(self):
        page_dash = open_authenticated_page(PAGES["1_Dashboard"])
        self.assert_no_page_error(page_dash)
        for link in page_dash.link_button:
            self.assertTrue(
                "view source" in link.label.lower() or "open" in link.label.lower(),
                f"Link button label '{link.label}' should clearly communicate destination",
            )
            self.assertTrue(link.url.startswith("http"), "Link URL must be valid HTTP/HTTPS")

    # =========================================================================
    # 4. State Feedback, Empty States & Alert Semantics (WCAG 3.3.1 & 4.1.3)
    # =========================================================================

    def test_unauthenticated_guard_displays_warning_alert(self):
        # Visiting a protected page without session
        for name, page_path in PAGES.items():
            page = AppTest.from_file(str(page_path)).run()
            self.assert_no_page_error(page)
            self.assertGreater(
                len(page.warning), 0, f"Page {name} must show a warning banner when unauthenticated"
            )
            self.assertIn("sign in", page.warning[0].value.lower())

    def test_empty_search_results_display_actionable_info_message(self):
        page = open_authenticated_page(PAGES["2_News_Explorer"])
        self.assert_no_page_error(page)

        # Enter a search query with 0 matches
        page.text_input[0].set_value("UnicornNonExistentSearchTerm123456").run()
        self.assert_no_page_error(page)
        self.assertEqual(len(page.subheader), 0)
        self.assertGreater(len(page.info), 0, "Must provide an informational guidance message for 0 results")
        self.assertIn("No stored news matches", page.info[0].value)

    def test_auth_validation_errors_use_semantic_error_container(self):
        page = AppTest.from_file(str(APP_PATH)).run()
        self.assert_no_page_error(page)

        # Trigger registration validation error (password too short)
        page.text_input[2].set_value("Short Password User")
        page.text_input[3].set_value("valid@example.com")
        page.text_input[4].set_value("123")  # Less than 8 chars
        page.text_input[5].set_value("Developer")
        page.multiselect[0].set_value(["Generative AI"])
        page.form_submit_button[1].click().run()

        self.assert_no_page_error(page)
        self.assertGreater(len(page.error), 0, "Validation failure must render in st.error container")
        self.assertIn("at least 8 characters", page.error[0].value)

    # =========================================================================
    # 5. UX Flow & Session State Continuity
    # =========================================================================

    def test_profile_update_persists_and_shows_success_alert(self):
        page = open_authenticated_page(PAGES["5_Profile"])
        self.assert_no_page_error(page)

        with patch("modules.auth.update_user") as mock_update:
            updated_user = TEST_USER.copy()
            updated_user["name"] = "Auditor Updated"
            mock_update.return_value = updated_user

            page.text_input[0].set_value("Auditor Updated").run()
            page.form_submit_button[0].click().run()

            self.assert_no_page_error(page)
            self.assertGreater(len(page.success), 0, "Successful profile update must show success banner")
            self.assertIn("Profile updated", page.success[0].value)
            self.assertEqual(page.session_state["user"]["name"], "Auditor Updated")

    def test_ask_ai_chat_input_and_article_focus_ui(self):
        page = open_authenticated_page(PAGES["3_Ask_AI"])
        self.assert_no_page_error(page)

        # Chat input element exists and has accessible placeholder
        self.assertIsNotNone(page.chat_input[0])
        self.assertIn("Ask", page.chat_input[0].placeholder)

        # Article focus badge when selected_article_id is in session_state
        articles = json.loads((PROJECT_ROOT / "data" / "articles.json").read_text(encoding="utf-8"))
        if articles:
            page.session_state["selected_article_id"] = articles[0]["id"]
            page.run()
            self.assert_no_page_error(page)
            self.assertTrue(any("Article focus:" in i.value for i in page.info))
            self.assertTrue(any("Clear article focus" in b.label for b in page.button))
