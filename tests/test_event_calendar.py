from tradingagents.dataflows import event_calendar as events


def test_calendar_filters_by_schedule_publication_date(monkeypatch, tmp_path):
    rows = [{'date': '2025-03-01', 'published_at': '2025-01-01', 'type': 'FOMC', 'source': 'official', 'status': 'confirmed'},
            {'date': '2025-04-01', 'published_at': '2025-02-20', 'type': 'FOMC', 'source': 'official'}]
    monkeypatch.setattr(events, '_official_events', lambda date: ([], []))
    monkeypatch.setattr(events, '_earnings', lambda *a: None)
    monkeypatch.setattr(events, 'get_config', lambda: {'event_calendar': {'events': rows}})
    out = events.get_event_calendar('ABC', '2025-02-01')
    assert '2025-03-01' in out and '2025-04-01' not in out


def test_historical_calendar_does_not_use_undated_schedule(monkeypatch, tmp_path):
    monkeypatch.setattr(events, 'get_config', lambda: {'data_cache_dir': str(tmp_path)})
    from unittest.mock import Mock
    monkeypatch.setattr(events.requests, 'get', lambda *a, **k: Mock(text='no schedule metadata'))
    monkeypatch.setattr(events, 'is_historical', lambda day: True)
    rows, notes = events._official_events('2025-02-01')
    assert rows == [] and len(notes) == 2


def test_old_official_schedule_metadata_allows_historical_calendar(monkeypatch, tmp_path):
    from unittest.mock import Mock
    document = '''2025 FOMC Meetings <div class="fomc-meeting__month"><strong>May</strong></div>
    <div class="fomc-meeting__date">6-7</div><div>Last Update: April 01, 2025</div>'''
    monkeypatch.setattr(events, 'get_config', lambda: {'data_cache_dir':str(tmp_path)})
    monkeypatch.setattr(events, 'is_historical', lambda day: True)
    monkeypatch.setattr(events.requests, 'get', lambda *a, **k: Mock(text=document))
    rows, notes = events._official_events('2025-04-15')
    assert rows[0]['date'] == '2025-05-07' and rows[0]['published_at'] == '2025-04-01'


def test_official_schedule_parsers():
    document = '''2025 FOMC Meetings <div class="fomc-meeting__month"><strong>May</strong></div>
    <div class="fomc-meeting__date">6-7</div>'''
    assert events._fomc_events(document)[0]['date'] == '2025-05-07'
    ics = 'BEGIN:VEVENT\nDTSTART:20250510T123000Z\nSUMMARY:Consumer Price Index\nEND:VEVENT'
    assert events._bls_events(ics)[0]['date'] == '2025-05-10'


def test_omb_schedule_maps_the_month_columns():
    document = """    The Employment Situation       8      5      5      2      7      4      2      6      3      8      5      3
        Consumer Price Index      13      11      10      13      12      10      14      11      14      14      10      10
        Personal Income and Outlays     28      25      31      29      27      25      29      25      30      28      24      22"""
    rows = events._omb_year_events(document, 2027, "annual schedule", "2026-10-01")
    assert len(rows) == 36
    assert ("2027-01-28", "PCE") in {(row["date"], row["type"]) for row in rows}
    assert ("2027-02-11", "CPI") in {(row["date"], row["type"]) for row in rows}
    assert {row["published_at"] for row in rows} == {"2026-10-01"}


def test_earnings_date_12_24_marked_suspicious():
    from tradingagents.dataflows.earnings_dates import check_earnings_date
    history = ["2025-12-17", "2024-12-18", "2023-12-16", "2022-12-17"]
    res = check_earnings_date("2026-12-24", history)
    assert res["status"] == "suspicious"
    assert any("Christmas Eve" in r for r in res["reasons"])
    assert any("deviates by 7 days" in r for r in res["reasons"])

