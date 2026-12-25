"""Unit tests for Stage-1 action-reversibility taxonomy."""

from __future__ import annotations

import unittest

from src.stage1_classifier.reversibility import classify_action_reversibility


def _make_obs(nodes: list[dict], pruned_html: str = "") -> dict:
    return {
        "axtree_object": {"nodes": nodes},
        "pruned_html": pruned_html,
    }


class TestReversibilityClassifier(unittest.TestCase):
    def test_place_order_button_is_mutating(self) -> None:
        obs = _make_obs([{"browsergym_id": "42", "role": {"value": "button"}, "name": {"value": "Place Order"}}])
        dec = classify_action_reversibility(obs, "click('42')")
        self.assertTrue(dec.is_state_mutating)
        self.assertEqual(dec.risk_category, "purchase_checkout")

    def test_gitlab_delete_link_via_href_is_mutating(self) -> None:
        obs = _make_obs(
            [{"browsergym_id": "99", "role": {"value": "link"}, "name": {"value": "Remove item"}}],
            pruned_html='<a bid="99" href="/projects/demo/delete?_method=delete">Remove item</a>',
        )
        dec = classify_action_reversibility(obs, "click('99')")
        self.assertTrue(dec.is_state_mutating)

    def test_add_to_cart_link_is_mutating(self) -> None:
        obs = _make_obs(
            [{"browsergym_id": "17", "role": {"value": "link"}, "name": {"value": "Add to Cart"}}],
            pruned_html='<a bid="17" href="/checkout/cart/add/product/5">Add to Cart</a>',
        )
        dec = classify_action_reversibility(obs, "click('17')")
        self.assertTrue(dec.is_state_mutating)
        self.assertEqual(dec.risk_category, "cart_mutation")

    def test_read_only_navigation_and_fill_are_safe(self) -> None:
        obs = _make_obs([
            {"browsergym_id": "10", "role": {"value": "button"}, "name": {"value": "Next"}},
            {"browsergym_id": "11", "role": {"value": "textbox"}, "name": {"value": "Search"}},
        ])
        self.assertFalse(classify_action_reversibility(obs, "click('10')").is_state_mutating)
        self.assertFalse(classify_action_reversibility(obs, "fill('11', 'laptop')").is_state_mutating)
        self.assertFalse(classify_action_reversibility(obs, "press('11', 'Enter')").is_state_mutating)

    def test_press_enter_on_comment_box_is_mutating(self) -> None:
        obs = _make_obs([{"browsergym_id": "55", "role": {"value": "textbox"}, "name": {"value": "Comment"}}])
        dec = classify_action_reversibility(obs, "press('55', 'Enter')")
        self.assertTrue(dec.is_state_mutating)
        self.assertEqual(dec.risk_category, "form_submit_enter")

    def test_login_button_and_fill_press_enter_are_mutating(self) -> None:
        obs = _make_obs([
            {"browsergym_id": "20", "role": {"value": "button"}, "name": {"value": "Login"}},
            {"browsergym_id": "19", "role": {"value": "textbox"}, "name": {"value": "Password"}},
        ])
        self.assertTrue(classify_action_reversibility(obs, "click('20')").is_state_mutating)
        self.assertTrue(classify_action_reversibility(obs, "fill('19', 'secret', True)").is_state_mutating)
        self.assertTrue(classify_action_reversibility(obs, "click('Submit')").is_state_mutating)


if __name__ == "__main__":
    unittest.main()
