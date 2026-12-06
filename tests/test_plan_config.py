"""`twbt plan` checks the design in docs/plan/config.json, the same file `twbt live` trades."""

import json
from unittest import mock

import twbt.cli as cli


def test_plan_reads_config(tmp_path):
    cfg = tmp_path / "config.json"
    cfg.write_text(json.dumps({"selected": "MOM", "n": 7, "unknown_key": 1}))
    seen = {}

    def fake_check(data, plan, log):
        seen["plan"] = plan
        return {}

    with mock.patch("twbt.research.plan.check", fake_check), \
         mock.patch("twbt.research.plan.save", lambda out, path: None), \
         mock.patch("twbt.cli.Data", lambda path: None):
        cli.main(["plan", "--config", str(cfg), "--out", str(tmp_path)])
    assert (seen["plan"].selected, seen["plan"].n, seen["plan"].keep_rank) == ("MOM", 7, 20)


def test_designs_add_sur_without_changing_the_search():
    from twbt.research.search import candidates, designs

    assert "SUR" in designs() and "SUR" not in candidates() and len(candidates()) == 10
