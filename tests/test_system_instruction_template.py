"""Tests for Jinja2 template rendering in system_instruction."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

from gemini_live.utils import render_system_instruction


def test_plain_string_skips_template_engine():
    hass = MagicMock()
    with patch("homeassistant.helpers.template.Template") as mock_tpl:
        assert render_system_instruction(hass, "Du heißt Nabu.") == "Du heißt Nabu."
        mock_tpl.assert_not_called()


def test_empty_string_returns_empty():
    assert render_system_instruction(MagicMock(), "") == ""


def test_none_hass_returns_raw_template():
    raw = "Heute ist {{ now().strftime('%Y-%m-%d') }}."
    assert render_system_instruction(None, raw) == raw


def test_renders_jinja_expression():
    hass = MagicMock()
    with patch("homeassistant.helpers.template.Template") as mock_tpl:
        mock_tpl.return_value.async_render.return_value = "Aussprache: Kaffkiez"
        result = render_system_instruction(
            hass, "Aussprache: {{ states('sensor.test') }}"
        )
        assert result == "Aussprache: Kaffkiez"
        mock_tpl.assert_called_once_with(
            "Aussprache: {{ states('sensor.test') }}", hass
        )
        mock_tpl.return_value.async_render.assert_called_once_with(parse_result=False)


def test_renders_block_template():
    hass = MagicMock()
    with patch("homeassistant.helpers.template.Template") as mock_tpl:
        mock_tpl.return_value.async_render.return_value = "rendered block"
        assert (
            render_system_instruction(hass, "{% if true %}ok{% endif %}")
            == "rendered block"
        )


def test_template_error_falls_back_to_raw_string():
    hass = MagicMock()
    raw = "Kaputtes {{ template"
    with patch("homeassistant.helpers.template.Template") as mock_tpl:
        mock_tpl.return_value.async_render.side_effect = ValueError("syntax error")
        assert render_system_instruction(hass, raw) == raw
