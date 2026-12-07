"""The MVP page and its findings page build from the outputs, with every placeholder filled, within the 16 MB artifact limit, and with no
data string able to close its script element."""
import json
import os
import re

import pytest

import build_app


@pytest.mark.data
def test_page_builds(tmp_path):
    dst, fdst = tmp_path / "mvp.html", tmp_path / "findings.html"
    build_app.main(dst=str(dst), findings_dst=str(fdst))
    html = dst.read_text(encoding="utf-8")
    assert dst.stat().st_size < 16e6
    assert "/*__" not in html and "__FINDINGS_URL__" not in html, "a template placeholder was not filled"
    # the findings page: the MVP's styles, its own data (no map shapes), a link back to the map
    fhtml = fdst.read_text(encoding="utf-8")
    assert "/*__" not in fhtml and "<!--__" not in fhtml and "__MAP_URL__" not in fhtml
    assert build_app.MAP_URL in fhtml and "--accent" in fhtml and fdst.stat().st_size < 4e6
    fscripts = re.findall(r"<script>(.*?)</script>", fhtml, flags=re.S)
    assert len(fscripts) == 2 and "dataset.theme" in fscripts[0]   # the theme, then the page
    assert "function findings()" in fscripts[1] and "tractPolys" not in fscripts[1]
    scripts = re.findall(r"<script>(.*?)</script>", html, flags=re.S)
    assert len(scripts) == 4                                         # the theme, route.js, search.js, then the page
    assert "dataset.theme" in scripts[0] and "RouteKit" in scripts[1] and "SearchKit" in scripts[2]
    route = re.search(r"const ROUTE = (\{.*?\});\n", scripts[3], flags=re.S)
    assert route and json.loads(route.group(1))["version"] == 2
    search = re.search(r"const SEARCH = (\{.*?\});\n", scripts[3], flags=re.S)
    assert search and json.loads(search.group(1))["version"] == 1
    data = json.loads(re.search(r"const D = (\{.*?\});\n", scripts[3], flags=re.S).group(1))
    assert len(data["tracts"]) == 2742
    # M. Nguyen's dashboard fields (27 Oct): closest listed tracts, each tract's road mix and surface / freeway scores
    assert len(data["near3"]) == 2742 and any(data["near3"])
    assert all(d is None or len(d) == 10 for d in data["dis"])
    # decision support (24 Nov): one suggested next step per tract, the rules' wording, the workflow and the card line
    assert len(data["act"]) == 2742 and all(a is None or (len(a) == 4 and 0 <= a[0] < len(data["decide"]["rules"]))
                                             for a in data["act"])
    assert {r["key"] for r in data["decide"]["rules"]} >= {"review", "evidence_first", "candidate", "no_call"}
    assert 'id="flow"' in html and "What to do here" in html and 'data-layer="act"' in html
    assert os.path.exists(build_app.OUT)
    # doctype, charset and viewport, then the CSP (a <meta> CSP counts only in <head>) before any script; no external
    # scripts; the only outside stylesheet is Google Fonts
    for page in (html, fhtml):
        assert page.startswith(build_app.HEAD + build_app.CSP_META)
        assert not re.search(r"<script[^>]+src=", page)
        assert set(re.findall(r'<link rel="stylesheet" href="(https://[^/"]+)', page)) == {"https://fonts.googleapis.com"}
