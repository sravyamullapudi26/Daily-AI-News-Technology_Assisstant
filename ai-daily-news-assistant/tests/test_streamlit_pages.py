"""Comprehensive functional tests for all Streamlit pages."""
from __future__ import annotations

import json
import unittest
from pathlib import Path
from unittest.mock import patch

import ollama
from streamlit.testing.v1 import AppTest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
APP_PATH = PROJECT_ROOT / "app.py"
PAGES = {
    name: PROJECT_ROOT / "pages" / f"{name}.py"
    for name in ["1_Dashboard", "2_News_Explorer", "3_Ask_AI", "5_Profile"]
}

ROOT_USER = {
    "id": "functional-test-user",
    "name": "Functional Tester",
    "email": "functional@example.invalid",
    "profession": "Tester",
    "interests": ["Generative AI", "AI Research"],
}


def open_page(page: Path, timeout: float = 10.0) -> AppTest:
    app = AppTest.from_file(str(page), default_timeout=timeout)
    app.session_state["user"] = ROOT_USER.copy()
    app.run(timeout=timeout)
    return app


def read_articles() -> list[dict]:
    path = PROJECT_ROOT / "data" / "articles.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return []


class StreamlitPageTests(unittest.TestCase):
    def assert_no_page_error(self, page: AppTest) -> None:
        self.assertEqual(list(page.exception), [])

    # ==================================================================
    # 1. Home / Authentication (app.py)
    # ==================================================================

    def test_home_renders_authentication_choices(self) -> None:
        page = AppTest.from_file(str(APP_PATH)).run()
        self.assert_no_page_error(page)
        self.assertIn("AI Daily News", page.title[0].value)
        self.assertGreaterEqual(len(page.text_input), 2)
        self.assertGreaterEqual(len(page.tabs), 2)

    def test_home_login_failure_shows_error(self) -> None:
        with patch("modules.auth.authenticate", return_value=None):
            page = AppTest.from_file(str(APP_PATH)).run()
            self.assert_no_page_error(page)
            page.text_input[0].set_value("test@example.invalid").run()
            page.text_input[1].set_value("wrong-password").run()
            page.form_submit_button[0].click().run()
        self.assert_no_page_error(page)
        self.assertEqual(len(page.error), 1)
        self.assertIn("incorrect", page.error[0].value)
        self.assertNotIn("user", page.session_state)

    def test_home_login_success_sets_user(self) -> None:
        with patch("modules.auth.authenticate", return_value=ROOT_USER.copy()):
            page = AppTest.from_file(str(APP_PATH)).run()
            self.assert_no_page_error(page)
            page.text_input[0].set_value("functional@example.invalid").run()
            page.text_input[1].set_value("valid-password").run()
            page.form_submit_button[0].click().run()
        self.assert_no_page_error(page)
        self.assertIn("user", page.session_state)
        self.assertEqual(page.session_state["user"]["name"], "Functional Tester")

    def test_home_registration_success_sets_user(self) -> None:
        new_user = {
            "id": "new-test-user",
            "name": "New User",
            "email": "new@example.invalid",
            "profession": "Developer",
            "interests": ["Machine Learning"],
        }
        with patch("modules.auth.register_user", return_value=new_user):
            page = AppTest.from_file(str(APP_PATH)).run()
            self.assert_no_page_error(page)
            page.text_input[2].set_value("New User").run()
            page.text_input[3].set_value("new@example.invalid").run()
            page.text_input[4].set_value("password123").run()
            page.text_input[5].set_value("Developer").run()
            page.multiselect[0].set_value(["Machine Learning"]).run()
            page.form_submit_button[1].click().run()
        self.assert_no_page_error(page)
        self.assertIn("user", page.session_state)
        self.assertEqual(page.session_state["user"]["name"], "New User")

    def test_home_registration_validation_error_shows_error(self) -> None:
        with patch(
            "modules.auth.register_user",
            side_effect=ValueError("Password must be at least 8 characters."),
        ):
            page = AppTest.from_file(str(APP_PATH)).run()
            page.text_input[2].set_value("Short").run()
            page.text_input[3].set_value("new@example.invalid").run()
            page.text_input[4].set_value("short").run()
            page.text_input[5].set_value("Developer").run()
            page.multiselect[0].set_value(["Machine Learning"]).run()
            page.form_submit_button[1].click().run()
        self.assert_no_page_error(page)
        self.assertEqual(len(page.error), 1)
        self.assertIn("8 characters", page.error[0].value)

    def test_home_authenticated_shows_welcome_and_dashboard_link(self) -> None:
        page = AppTest.from_file(str(APP_PATH))
        page.session_state["user"] = ROOT_USER.copy()
        page.run()
        self.assert_no_page_error(page)
        self.assertTrue(any("Welcome back, Functional Tester" in t.value for t in page.title))
        self.assertTrue(any("dashboard foundation is ready" in i.value for i in page.info))
        self.assertEqual(len(page.button), 1)
        self.assertEqual(page.button[0].label, "Log out")

    def test_home_logout_clears_user_session(self) -> None:
        page = AppTest.from_file(str(APP_PATH))
        page.session_state["user"] = ROOT_USER.copy()
        page.run()
        self.assertIn("user", page.session_state)
        page.button[0].click().run()
        self.assertNotIn("user", page.session_state)

    # ==================================================================
    # 2. Dashboard (1_Dashboard.py)
    # ==================================================================

    def test_dashboard_unauthenticated_blocks_access(self) -> None:
        page = AppTest.from_file(str(PAGES["1_Dashboard"])).run()
        self.assert_no_page_error(page)
        self.assertTrue(any("Please sign in" in w.value for w in page.warning))
        self.assertEqual(len(page.subheader), 0)

    def test_dashboard_shows_ranked_articles(self) -> None:
        page = open_page(PAGES["1_Dashboard"])
        self.assert_no_page_error(page)
        self.assertGreater(len(page.subheader), 0)
        self.assertGreater(len(page.link_button), 0)

    def test_dashboard_shows_ranked_for_caption(self) -> None:
        page = open_page(PAGES["1_Dashboard"])
        self.assert_no_page_error(page)
        captions = [c.value for c in page.caption]
        self.assertTrue(any("Ranked for:" in c for c in captions))
        self.assertTrue(any("Generative AI" in c for c in captions))

    def test_dashboard_shows_verification_status(self) -> None:
        page = open_page(PAGES["1_Dashboard"])
        self.assert_no_page_error(page)
        captions = [c.value for c in page.caption]
        self.assertTrue(
            any("Credible" in c or "Official" in c or "preprint" in c for c in captions)
        )

    def test_dashboard_refresh_action_shows_result(self) -> None:
        with patch("modules.news_collector.ingest_all", return_value={"fetched": 1, "added": 1, "errors": []}):
            page = open_page(PAGES["1_Dashboard"])
            page.button[0].click().run()
        self.assert_no_page_error(page)
        self.assertIn("Added 1 new records", page.success[0].value)

    def test_dashboard_refresh_ranks_latest_news_first_date_and_time_wise(self) -> None:
        mock_articles = [
            {
                "id": "old-matching-interest",
                "title": "Generative AI Breakthrough from Last Month",
                "summary": "Older article about Generative AI.",
                "category": "Generative AI",
                "source": "TechCrunch AI",
                "source_url": "https://example.invalid/old",
                "verification_status": "Credible reporting",
                "published_at": "2026-09-01T10:00:00+00:00",
            },
            {
                "id": "brand-new-article",
                "title": "Brand New Robotics and Hardware Advance",
                "summary": "Latest news published today.",
                "category": "Robotics",
                "source": "OpenAI News",
                "source_url": "https://example.invalid/latest",
                "verification_status": "Official announcement",
                "published_at": "2026-10-30T10:00:00+00:00",
            },
        ]
        with patch("modules.news_collector.ingest_all", return_value={"fetched": 2, "added": 1, "errors": []}), \
             patch("modules.storage.read_json", return_value=mock_articles):
            page = open_page(PAGES["1_Dashboard"])
            page.button[0].click().run()

        self.assert_no_page_error(page)
        # The latest news by publication date and time must appear first at index 0
        self.assertGreaterEqual(len(page.subheader), 2)
        self.assertEqual(page.subheader[0].value, "Brand New Robotics and Hardware Advance")
        self.assertEqual(page.subheader[1].value, "Generative AI Breakthrough from Last Month")

    def test_dashboard_refresh_no_new_articles_shows_info(self) -> None:
        with patch("modules.news_collector.ingest_all", return_value={"fetched": 5, "added": 0, "errors": []}):
            page = open_page(PAGES["1_Dashboard"])
            page.button[0].click().run()
        self.assert_no_page_error(page)
        self.assertEqual(len(page.success), 0)
        self.assertGreater(len(page.info), 0)
        self.assertTrue(any("No new records" in i.value for i in page.info))

    def test_dashboard_refresh_with_source_error_shows_warning(self) -> None:
        with patch(
            "modules.news_collector.ingest_all",
            return_value={"fetched": 3, "added": 1, "errors": ["arXiv: connection timeout"]},
        ):
            page = open_page(PAGES["1_Dashboard"])
            page.button[0].click().run()
        self.assert_no_page_error(page)
        self.assertGreater(len(page.warning), 0)
        self.assertTrue(any("could not be refreshed" in w.value for w in page.warning))

    def test_dashboard_empty_state_shows_message(self) -> None:
        with patch("modules.storage.read_json", return_value=[]):
            page = open_page(PAGES["1_Dashboard"])
        self.assert_no_page_error(page)
        self.assertGreater(len(page.info), 0)
        self.assertTrue(any("No live news" in i.value for i in page.info))
        self.assertEqual(len(page.subheader), 0)

    # ==================================================================
    # 3. News Explorer (2_News_Explorer.py)
    # ==================================================================

    def test_news_explorer_unauthenticated_blocks_access(self) -> None:
        page = AppTest.from_file(str(PAGES["2_News_Explorer"])).run()
        self.assert_no_page_error(page)
        self.assertTrue(any("Please sign in" in w.value for w in page.warning))
        self.assertEqual(len(page.subheader), 0)

    def test_news_explorer_empty_state_shows_info(self) -> None:
        with patch("modules.storage.read_json", return_value=[]):
            page = open_page(PAGES["2_News_Explorer"])
        self.assert_no_page_error(page)
        self.assertTrue(any("No articles are stored yet" in i.value for i in page.info))
        self.assertEqual(len(page.subheader), 0)

    def test_news_explorer_search_filters_results(self) -> None:
        page = open_page(PAGES["2_News_Explorer"])
        self.assert_no_page_error(page)
        page.text_input[0].set_value("OpenAI").run()
        self.assert_no_page_error(page)
        self.assertGreater(len(page.subheader), 0)
        haystacks = [
            f"{sub.value} {page.caption[i].value if i < len(page.caption) else ''}"
            for i, sub in enumerate(page.subheader)
        ]
        self.assertTrue(any("OpenAI" in h for h in haystacks))

    def test_news_explorer_filter_by_source(self) -> None:
        page = open_page(PAGES["2_News_Explorer"])
        self.assert_no_page_error(page)
        self.assertIn("Source", page.selectbox[0].label)
        # Select the first concrete source after 'All sources'
        options = page.selectbox[0].options
        self.assertGreater(len(options), 1)
        selected_source = options[1]
        page.selectbox[0].select(selected_source).run()
        self.assert_no_page_error(page)
        self.assertGreater(len(page.subheader), 0)

    def test_news_explorer_filter_by_category(self) -> None:
        page = open_page(PAGES["2_News_Explorer"])
        self.assert_no_page_error(page)
        self.assertIn("Category", page.selectbox[1].label)
        options = page.selectbox[1].options
        self.assertGreater(len(options), 1)
        selected_category = options[1]
        page.selectbox[1].select(selected_category).run()
        self.assert_no_page_error(page)
        self.assertGreater(len(page.subheader), 0)

    def test_news_explorer_no_matching_results_shows_info(self) -> None:
        page = open_page(PAGES["2_News_Explorer"])
        self.assert_no_page_error(page)
        page.text_input[0].set_value("nonexistent_random_token_99999").run()
        self.assert_no_page_error(page)
        self.assertEqual(len(page.subheader), 0)
        self.assertTrue(any("No stored news matches these filters" in i.value for i in page.info))

    def test_news_explorer_ask_ai_button_sets_focus_and_switches_page(self) -> None:
        articles = read_articles()
        self.assertGreater(len(articles), 0)
        expected_article_id = articles[0]["id"]
        with patch("streamlit.switch_page") as mock_switch:
            page = open_page(PAGES["2_News_Explorer"])
            self.assert_no_page_error(page)
            page.button[0].click().run()
        self.assert_no_page_error(page)
        self.assertEqual(page.session_state["selected_article_id"], expected_article_id)
        mock_switch.assert_called_once_with("pages/3_Ask_AI.py")

    # ==================================================================
    # 4. Ask AI (3_Ask_AI.py)
    # ==================================================================

    def test_ask_ai_unauthenticated_blocks_access(self) -> None:
        page = AppTest.from_file(str(PAGES["3_Ask_AI"])).run()
        self.assert_no_page_error(page)
        self.assertTrue(any("Please sign in" in w.value for w in page.warning))
        self.assertEqual(len(page.chat_input), 0)

    def test_ask_ai_empty_state_shows_info(self) -> None:
        with patch("modules.storage.read_json", return_value=[]):
            page = open_page(PAGES["3_Ask_AI"])
        self.assert_no_page_error(page)
        self.assertTrue(any("No news has been stored yet" in i.value for i in page.info))
        self.assertEqual(len(page.chat_input), 0)

    def test_ask_ai_article_focus_banner_and_clear_focus(self) -> None:
        articles = read_articles()
        self.assertGreater(len(articles), 0)
        focused_article = articles[0]
        app = AppTest.from_file(str(PAGES["3_Ask_AI"]))
        app.session_state["user"] = ROOT_USER.copy()
        app.session_state["selected_article_id"] = focused_article["id"]
        app.run()
        self.assert_no_page_error(app)
        self.assertTrue(any(focused_article["title"] in i.value for i in app.info))
        # Click "Clear article focus" button
        app.button[0].click().run()
        self.assert_no_page_error(app)
        self.assertNotIn("selected_article_id", app.session_state)
        self.assertFalse(any("Article focus:" in i.value for i in app.info))

    def test_ask_ai_renders_prior_chat_messages(self) -> None:
        app = AppTest.from_file(str(PAGES["3_Ask_AI"]))
        app.session_state["user"] = ROOT_USER.copy()
        app.session_state["chat_messages"] = [
            {"id": "q-0", "role": "user", "content": "Tell me about Grok"},
            {"id": "a-0", "role": "assistant", "content": "Grok released Odyssey footage.", "citations": []},
        ]
        app.run()
        self.assert_no_page_error(app)
        self.assertEqual(len(app.chat_message), 2)
        self.assertIn("Tell me about Grok", app.chat_message[0].markdown[0].value)
        self.assertIn("Grok released Odyssey footage.", app.chat_message[1].markdown[0].value)

    def test_ask_ai_returns_cited_retrieval_when_ollama_is_offline(self) -> None:
        offline = lambda **_: (_ for _ in ()).throw(RuntimeError("offline for test"))
        with patch.object(ollama, "chat", side_effect=offline), patch("modules.storage.write_json"):
            page = open_page(PAGES["3_Ask_AI"])
            page.chat_input[0].set_value("What does OpenAI say?").run()
        self.assert_no_page_error(page)
        self.assertEqual(len(page.chat_message), 2)
        self.assertTrue(any("source-grounded retrieval result" in item.value for item in page.markdown))
        self.assertTrue(any("Ollama was not available" in c.value for c in page.caption))

    def test_ask_ai_synthesizes_answer_when_ollama_is_online(self) -> None:
        mock_response = {"message": {"content": "Here is an AI synthesis of Grok Odyssey."}}
        with patch.object(ollama, "chat", return_value=mock_response), patch("modules.storage.write_json"):
            page = open_page(PAGES["3_Ask_AI"])
            page.chat_input[0].set_value("What is Grok Odyssey?").run()
        self.assert_no_page_error(page)
        self.assertEqual(len(page.chat_message), 2)
        self.assertTrue(any("Here is an AI synthesis" in m.value for m in page.markdown))
        self.assertFalse(any("Ollama was not available" in c.value for c in page.caption))

    def test_ask_ai_renders_open_cite_source_link_button(self) -> None:
        app = AppTest.from_file(str(PAGES["3_Ask_AI"]))
        app.session_state["user"] = ROOT_USER.copy()
        app.session_state["chat_messages"] = [
            {"id": "q-0", "role": "user", "content": "What is Frontier AI?"},
            {
                "id": "a-0",
                "role": "assistant",
                "content": "• Summary: Research on frontier AI scaling.",
                "citations": [
                    {
                        "id": "c-1",
                        "source": "TechCrunch",
                        "source_url": "https://techcrunch.com/article-1",
                    }
                ],
            },
        ]
        app.run()
        self.assert_no_page_error(app)
        self.assertTrue(any("Open cite source" in btn.label for btn in app.link_button))
        self.assertEqual(app.link_button[0].url, "https://techcrunch.com/article-1")

    # ==================================================================
    # 5. Profile (5_Profile.py)
    # ==================================================================

    def test_profile_unauthenticated_blocks_access(self) -> None:
        page = AppTest.from_file(str(PAGES["5_Profile"])).run()
        self.assert_no_page_error(page)
        self.assertTrue(any("Please sign in" in w.value for w in page.warning))
        self.assertEqual(len(page.text_input), 0)

    def test_profile_renders_editable_preferences(self) -> None:
        page = open_page(PAGES["5_Profile"])
        self.assert_no_page_error(page)
        self.assertGreaterEqual(len(page.text_input), 2)
        self.assertEqual(len(page.multiselect), 1)
        self.assertEqual(page.text_input[0].value, ROOT_USER["name"])
        self.assertEqual(page.text_input[1].value, ROOT_USER["profession"])
        self.assertEqual(page.multiselect[0].value, ROOT_USER["interests"])

    def test_profile_update_success_updates_session_and_shows_success(self) -> None:
        updated_user = ROOT_USER.copy()
        updated_user["name"] = "Updated Name"
        updated_user["profession"] = "Senior Engineer"
        with patch("modules.auth.update_user", return_value=updated_user):
            page = open_page(PAGES["5_Profile"])
            page.text_input[0].set_value("Updated Name").run()
            page.text_input[1].set_value("Senior Engineer").run()
            page.form_submit_button[0].click().run()
        self.assert_no_page_error(page)
        self.assertEqual(page.session_state["user"]["name"], "Updated Name")
        self.assertEqual(page.session_state["user"]["profession"], "Senior Engineer")
        self.assertTrue(any("Profile updated" in s.value for s in page.success))

    def test_profile_update_validation_error_shows_error(self) -> None:
        with patch(
            "modules.auth.update_user",
            side_effect=ValueError("Name and profession are required."),
        ):
            page = open_page(PAGES["5_Profile"])
            page.text_input[0].set_value("").run()
            page.form_submit_button[0].click().run()
        self.assert_no_page_error(page)
        self.assertEqual(len(page.error), 1)
        self.assertIn("required", page.error[0].value)


if __name__ == "__main__":
    unittest.main(verbosity=2)
