import csv
import json
from dataclasses import FrozenInstanceError

import pytest

from nexus.messages import (
    CFP,
    LOG_COLUMNS,
    Award,
    Bid,
    Counter,
    Decline,
    Disruption,
    Message,
    MessageLog,
)

BASE = dict(minute=5.0, sender="Commuter", receiver="Metro")


def make_cfp(**kw):
    fields = dict(BASE, cfp_id="c1", origin="p1", destination="p3", depart_min=720.0)
    fields.update(kw)
    return CFP(**fields)


def make_bid(**kw):
    fields = dict(BASE, cfp_id="c1", edge_ids=("e1", "e2"), minutes=20.0, fare_low=30.0, fare_high=40.0)
    fields.update(kw)
    return Bid(**fields)


def make_decline(**kw):
    fields = dict(BASE, cfp_id="c1", reason="no vehicle")
    fields.update(kw)
    return Decline(**fields)


def make_counter(**kw):
    fields = dict(BASE, cfp_id="c1", max_fare=35.0)
    fields.update(kw)
    return Counter(**fields)


def make_award(**kw):
    fields = dict(BASE, cfp_id="c1", edge_ids=["e1", "e2"])
    fields.update(kw)
    return Award(**fields)


def make_disruption(**kw):
    fields = dict(BASE, cause="delay", target="TOY_PINK", delay_min=6.0)
    fields.update(kw)
    return Disruption(**fields)


# ---- construction and kinds ------------------------------------------


def test_kinds():
    assert make_cfp().kind == "CFP"
    assert make_bid().kind == "Bid"
    assert make_decline().kind == "Decline"
    assert make_counter().kind == "Counter"
    assert make_award().kind == "Award"
    assert make_disruption().kind == "Disruption"
    assert Message.kind == "message"


def test_messages_are_frozen_and_comparable():
    cfp = make_cfp()
    with pytest.raises(FrozenInstanceError):
        cfp.minute = 9.0
    assert make_cfp() == make_cfp()
    assert make_cfp() != make_cfp(cfp_id="c2")


def test_edge_ids_become_tuples():
    assert make_award().edge_ids == ("e1", "e2")
    assert make_bid(edge_ids=["a"]).edge_ids == ("a",)


def test_optional_fields_default_to_none():
    cfp = make_cfp()
    assert cfp.max_fare is None and cfp.max_minutes is None
    assert make_bid().estimated is False
    assert make_disruption().until_min is None


# ---- validation ------------------------------------------------------

BAD = [
    (make_cfp, dict(minute=-1.0)),
    (make_cfp, dict(sender="")),
    (make_cfp, dict(receiver="")),
    (make_cfp, dict(cfp_id="")),
    (make_cfp, dict(origin="")),
    (make_cfp, dict(destination="")),
    (make_cfp, dict(depart_min=-1.0)),
    (make_cfp, dict(max_fare=-1.0)),
    (make_cfp, dict(max_minutes=-1.0)),
    (make_bid, dict(cfp_id="")),
    (make_bid, dict(edge_ids=())),
    (make_bid, dict(minutes=-1.0)),
    (make_bid, dict(fare_low=-1.0)),
    (make_bid, dict(fare_low=50.0, fare_high=40.0)),
    (make_decline, dict(reason="")),
    (make_decline, dict(cfp_id="")),
    (make_counter, dict(max_fare=None, max_minutes=None)),
    (make_counter, dict(max_fare=-1.0)),
    (make_counter, dict(max_fare=None, max_minutes=-1.0)),
    (make_award, dict(edge_ids=())),
    (make_award, dict(cfp_id="")),
    (make_disruption, dict(cause="alien")),
    (make_disruption, dict(target="")),
    (make_disruption, dict(delay_min=-1.0)),
    (make_disruption, dict(until_min=1.0)),  # before minute 5
]


@pytest.mark.parametrize("maker, overrides", BAD)
def test_messages_reject_bad_values(maker, overrides):
    with pytest.raises(ValueError):
        maker(**overrides)


def test_valid_edge_cases_are_accepted():
    make_bid(fare_low=0.0, fare_high=0.0, minutes=0.0)
    make_counter(max_fare=None, max_minutes=0.0)
    make_disruption(until_min=5.0)  # ends the same minute it starts
    make_cfp(minute=0.0, max_fare=0.0, max_minutes=0.0)


# ---- log -------------------------------------------------------------


def sample_log():
    log = MessageLog()
    log.append(make_cfp())
    log.append(make_bid(sender="Metro", receiver="Commuter"))
    log.append(make_decline(sender="Auto", receiver="Commuter"))
    log.append(make_counter())
    log.append(make_award())
    log.append(make_disruption(cause="closure", target="e1", delay_min=0.0, until_min=30.0))
    return log


def test_log_order_counts_and_filter():
    log = sample_log()
    assert len(log) == 6
    assert [m.kind for m in log.messages()] == [
        "CFP", "Bid", "Decline", "Counter", "Award", "Disruption",
    ]
    assert log.counts() == {
        "CFP": 1, "Bid": 1, "Decline": 1, "Counter": 1, "Award": 1, "Disruption": 1,
    }
    assert len(log.of_kind("Bid")) == 1
    assert log.of_kind("Nothing") == []


def test_log_counts_repeats():
    log = MessageLog()
    for _ in range(3):
        log.append(make_decline())
    assert log.counts() == {"Decline": 3}


def test_log_only_accepts_messages():
    with pytest.raises(TypeError):
        MessageLog().append("hello")


def test_messages_list_is_a_copy():
    log = sample_log()
    log.messages().clear()
    assert len(log) == 6


def test_rows_have_the_documented_columns_and_json_detail():
    rows = sample_log().rows()
    assert [row["seq"] for row in rows] == [1, 2, 3, 4, 5, 6]
    assert all(set(row) == set(LOG_COLUMNS) for row in rows)
    bid = rows[1]
    assert bid["kind"] == "Bid" and bid["sender"] == "Metro" and bid["cfp_id"] == "c1"
    assert json.loads(bid["detail"]) == {
        "edge_ids": ["e1", "e2"], "minutes": 20.0, "fare_low": 30.0,
        "fare_high": 40.0, "estimated": False,
    }
    disruption = rows[5]
    assert disruption["cfp_id"] == ""
    assert json.loads(disruption["detail"])["cause"] == "closure"


def test_csv_round_trip_creates_folders(tmp_path):
    log = sample_log()
    path = tmp_path / "logs" / "messages.csv"
    log.write_csv(path)
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        assert tuple(reader.fieldnames) == LOG_COLUMNS
        rows = list(reader)
    assert [row["kind"] for row in rows] == [m.kind for m in log.messages()]
    assert [row["seq"] for row in rows] == ["1", "2", "3", "4", "5", "6"]
    assert json.loads(rows[0]["detail"])["origin"] == "p1"


def test_empty_log_writes_only_a_header(tmp_path):
    path = tmp_path / "messages.csv"
    MessageLog().write_csv(path)
    assert path.read_text(encoding="utf-8").strip() == ",".join(LOG_COLUMNS)