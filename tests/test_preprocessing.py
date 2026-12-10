import unittest

from src.preprocessing import (
    extract_url_features,
    extract_suspicious_features,
    normalize_obfuscated_words,
    preprocess_text,
)


class PreprocessingTests(unittest.TestCase):
    def test_html_is_removed(self) -> None:
        text = preprocess_text("<b>Hello</b> friend", set(), None)
        self.assertEqual(text, "hello friend")

    def test_url_is_preserved_as_feature_token(self) -> None:
        text = "Visit http://example.com now"
        features = extract_url_features(text)
        processed = preprocess_text(text, set(), None)
        self.assertEqual(features["url_count"], 1)
        self.assertIn("urltoken", processed)

    def test_number_and_currency_are_preserved_as_tokens(self) -> None:
        processed = preprocess_text("Win $500 today", set(), None)
        self.assertIn("currencysymbol", processed)
        self.assertIn("numbertoken", processed)

    def test_stop_words_are_removed_and_text_is_lowercase(self) -> None:
        processed = preprocess_text("The Prize IS waiting", {"the", "is"}, None)
        self.assertEqual(processed, "prize waiting")

    def test_obfuscated_text_is_normalized(self) -> None:
        normalized = normalize_obfuscated_words("CL1CK to W1N now")
        self.assertIn("click", normalized)
        self.assertIn("win", normalized)

    def test_suspicious_domain_feature_is_detected(self) -> None:
        features = extract_url_features("Go to http://prize.xyz/claim")
        self.assertEqual(features["url_count"], 1)
        self.assertEqual(features["has_suspicious_url"], 1)

    def test_stop_word_only_text_keeps_fallback_tokens(self) -> None:
        processed = preprocess_text("the and", {"the", "and"}, None)
        self.assertEqual(processed, "the and")

    def test_suspicious_words_and_characters_are_counted(self) -> None:
        features = extract_suspicious_features("URGENT: claim your prize!!!")
        self.assertEqual(features["suspicious_word_count"], 3)

    def test_unusual_characters_are_identified(self) -> None:
        features = extract_suspicious_features("Offer 🎉🎉 — now")
        self.assertEqual(features["unusual_character_count"], 3)

    def test_common_quote_characters_are_not_unusual(self) -> None:
        features = extract_suspicious_features(
            """'apostrophe' "straight quotes" ‘curly apostrophe’ “curly quotes”"""
        )
        self.assertEqual(features["unusual_character_count"], 0)

    def test_generic_account_term_is_not_counted_as_suspicious(self) -> None:
        features = extract_suspicious_features("Your account details were updated.")
        self.assertEqual(features["suspicious_word_count"], 0)

    def test_generic_account_click_verify_terms_are_not_model_tokens(self) -> None:
        text = "Your account is active. Click here to verify it."
        processed = preprocess_text(text, set(), None)

        self.assertNotIn("account", processed.split())
        self.assertNotIn("click", processed.split())
        self.assertNotIn("verify", processed.split())
        self.assertEqual(extract_suspicious_features(text)["suspicious_word_count"], 0)
        self.assertEqual(preprocess_text("account click verify", set(), None), "")


if __name__ == "__main__":
    unittest.main()
