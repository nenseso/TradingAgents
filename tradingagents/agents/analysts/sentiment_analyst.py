"""Sentiment analyst: one sentiment report from three sources.

The node fetches its sources before calling the model and puts them in the
prompt, so the model reports on data it was given rather than inventing posts:

  1. News headlines: Yahoo Finance
  2. StockTwits messages: the cashtag stream, with Bullish/Bearish tags
  3. Reddit posts: r/wallstreetbets, r/stocks, r/investing, crypto communities for a crypto pair, or commodity/futures communities for a future

Each source is trimmed to the analysis window. With a TypeSafe key, the social
posts are screened by Jev first (see post_screen). These feeds serve recent items
and are not archived, so a historical run's sentiment inputs are not
point-in-time.

The report is a SentimentReport through structured output where the provider
supports it and free text otherwise, so the band, score and confidence header
reads the same across providers.
"""

from datetime import datetime, timedelta

from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder

from tradingagents.agents.context import (
    DATA_NOT_INSTRUCTIONS,
    build_static_instrument_instruction,
    get_language_instruction,
    get_runtime_instrument_data_from_state,
    is_etf_instrument,
    wrap_untrusted_data,
)
from tradingagents.agents.post_screen import jev_screen
from tradingagents.agents.schemas import SentimentReport, render_sentiment_report
from tradingagents.agents.structured import (
    NO_EXTERNAL_TOOLS,
    bind_structured,
    invoke_structured_or_freetext,
)
from tradingagents.agents.tool_audit import PrefetchAudit
from tradingagents.agents.tools import get_news as get_news
from tradingagents.dataflows.vendors.reddit import (
    COMMODITY_SUBREDDITS,
    CRYPTO_SUBREDDITS,
    DEFAULT_SUBREDDITS,
    FUTURES_SUBREDDITS,
    fetch_reddit_posts,
    subreddits_for,
)
from tradingagents.dataflows.vendors.stocktwits import fetch_stocktwits_messages


def _seven_days_back(trade_date: str) -> str:
    return (datetime.strptime(trade_date, "%Y-%m-%d") - timedelta(days=7)).strftime("%Y-%m-%d")


def fetch_vix_indicator(as_of_date: str) -> str:
    """Fetch VIX (VIXCLS) level and 1-year historical percentile from FRED."""
    try:
        from tradingagents.dataflows.vendors.fred import _fred_today, _request
        pit = min(as_of_date, _fred_today())
        realtime = {"realtime_start": pit, "realtime_end": pit}
        end_dt = datetime.strptime(as_of_date, "%Y-%m-%d")
        fetch_start = (end_dt - timedelta(days=365)).strftime("%Y-%m-%d")
        obs = _request(
            "series/observations",
            {
                "series_id": "VIXCLS",
                "observation_start": fetch_start,
                "observation_end": as_of_date,
                "sort_order": "asc",
                **realtime,
            },
        ).get("observations", [])
        points = [(o["date"], float(o["value"])) for o in obs if o.get("value") not in (".", None, "")]
        if not points:
            return "VIX (VIXCLS) data unavailable from FRED for the specified window."
        latest_date, latest_vix = points[-1]
        vals = [p[1] for p in points]
        rank = sum(1 for v in vals if v <= latest_vix)
        pct = (rank / len(vals)) * 100
        min_v = min(vals)
        max_v = max(vals)
        return (
            f"- **Latest VIX ({latest_date})**: {latest_vix:.2f}\n"
            f"- **1-Year Historical Range**: {min_v:.2f} - {max_v:.2f}\n"
            f"- **1-Year Historical Percentile**: {pct:.1f}%\n"
            f"- **Interpretation**: {'Extreme Fear (High Volatility)' if pct > 85 else 'Elevated Caution' if pct > 65 else 'Neutral / Normal Volatility' if pct > 35 else 'Complacency / Low Volatility'}"
        )
    except Exception as exc:
        return f"VIX indicator unavailable: {exc}"


def create_sentiment_analyst(llm, *, audit_enabled: bool = False):
    """Create a sentiment analyst node for the trading graph.

    Pre-fetches news + StockTwits + Reddit data, injects them into the
    prompt as structured blocks, and produces a deterministic sentiment
    report via structured output (with a free-text fallback for providers
    that do not support it).
    """
    structured_llm = bind_structured(llm, SentimentReport, "Sentiment Analyst")

    def sentiment_analyst_node(state):
        audit = PrefetchAudit("Sentiment Analyst", "social", audit_enabled)
        ticker = state["company_of_interest"]
        end_date = state["trade_date"]
        start_date = _seven_days_back(end_date)

        # Pre-fetch all three sources. Each fetcher degrades gracefully and
        # returns a string (no exceptions surface from here), so the LLM
        # always sees something — either real data or a clear placeholder.
        shared_news = state.get("shared_news")
        reused_news = bool(shared_news)
        news_meta = state.get("news_cache_metadata")
        if not shared_news:
            from tradingagents.dataflows.news_cache import get_or_cache_news
            shared_news, news_meta = get_or_cache_news(ticker, end_date)
            state["shared_news"] = shared_news
            state["news_cache_metadata"] = news_meta
        news_block = shared_news
        dated_args = {"ticker": ticker, "as_of_date": end_date}
        audit.shared_news(dated_args, news_block, news_meta, reused=reused_news)
        # Pass the analysis window so a historical run trims social posts to it
        # instead of leaking today's chatter into a backtest (#1220).
        screen = jev_screen(ticker)
        stocktwits_block = fetch_stocktwits_messages(
            ticker, limit=30, start_date=start_date, end_date=end_date, screen=screen
        )
        subreddits = subreddits_for(ticker)
        reddit_block = fetch_reddit_posts(
            ticker, subreddits, start_date=start_date, end_date=end_date, screen=screen
        )
        social_args = {"ticker": ticker, "start_date": start_date, "end_date": end_date}
        audit.add("stocktwits", {**social_args, "limit": 30}, stocktwits_block)
        audit.add("reddit", {**social_args, "subreddits": subreddits}, reddit_block)

        latest_earnings_date = get_latest_earnings_release_date(ticker, end_date)
        audit.add("latest_earnings_date", dated_args, latest_earnings_date, empty_unavailable=True)

        is_etf = (state.get("asset_type") == "etf") or is_etf_instrument(
            ticker, config=state.get("config"), identity=state.get("identity")
        )
        instrument_instruction = build_static_instrument_instruction(
            ticker, "etf" if is_etf else state.get("asset_type", "stock")
        )
        vix_block = fetch_vix_indicator(end_date) if is_etf else None
        polymarket_block = None
        if is_etf:
            audit.add("vix", {"series": "VIXCLS", "as_of_date": end_date}, vix_block,
                      source="FRED", empty_unavailable=True)
            # Short, separate queries match better than one bundled phrase.
            from tradingagents.dataflows.vendors.polymarket import get_prediction_markets
            blocks = []
            for idx, topic in enumerate(("recession 2026", "Fed rate cut 2026")):
                try:
                    block = get_prediction_markets(topic, as_of_date=end_date)
                except Exception as exc:
                    block = f"Polymarket data unavailable for '{topic}': {exc}"
                blocks.append(block or "")
                audit.add("polymarket", {"topic": topic, "as_of_date": end_date}, block,
                          source="Polymarket", suffix=f":{idx}", empty_unavailable=True)
            polymarket_block = "\n\n".join(blocks)

        event_calendar = state.get("event_calendar")
        reused_calendar = bool(event_calendar)
        calendar_failure = None
        if not event_calendar:
            try:
                from tradingagents.dataflows.event_calendar import get_event_calendar
                event_calendar = get_event_calendar(ticker, end_date)
            except Exception as exc:
                event_calendar = None
                if audit_enabled:
                    calendar_failure = f"Calendar unavailable: {exc}"
        audit.add("event_calendar", dated_args, calendar_failure or event_calendar,
                  origin="state_reused" if reused_calendar else "fetched", empty_unavailable=True)

        system_message = _build_system_message(
            ticker=ticker,
            start_date=start_date,
            end_date=end_date,
            subreddits=subreddits,
            output_language=state.get("output_language"),
            is_etf=is_etf,
        )
        data = [
            ("instrument_and_run_context", get_runtime_instrument_data_from_state(state)),
            ("news", news_block),
            ("stocktwits", stocktwits_block),
            ("reddit", reddit_block),
            ("latest_earnings_date", latest_earnings_date),
            ("Official Event Calendar", event_calendar or "Official event calendar unavailable."),
        ]
        if is_etf:
            data.extend([
                ("FRED VIX", vix_block or "VIX data not available."),
                ("Polymarket", polymarket_block or "Polymarket data not available."),
            ])

        prompt = ChatPromptTemplate.from_messages(
            [
                (
                    "system",
                    "You are a helpful AI assistant, collaborating with other assistants."
                    " Report what your tools support; another agent decides the trade."
                    # No tool-calling here: the data is pre-fetched into the
                    # prompt, so tool-range wording would only invite a
                    # hallucinated tool call (#1130).
                    " Today's date is {current_date}; treat it as 'now' for all analysis. {instrument_instruction}"
                    " " + NO_EXTERNAL_TOOLS + "\n{system_message}\n" + DATA_NOT_INSTRUCTIONS,
                ),
                HumanMessage(content="\n\n".join(
                    wrap_untrusted_data(label, body) for label, body in data if body
                )),
                MessagesPlaceholder(variable_name="messages"),
            ]
        )

        prompt = prompt.partial(system_message=system_message)
        prompt = prompt.partial(current_date=end_date)
        prompt = prompt.partial(instrument_instruction=instrument_instruction)

        # Format the template into a concrete message list so the structured
        # and free-text paths receive the same input. No bind_tools — the
        # data is already in the prompt.
        formatted_messages = prompt.format_messages(messages=state["messages"])

        report_text = invoke_structured_or_freetext(
            structured_llm,
            llm,
            formatted_messages,
            render_sentiment_report,
            "Sentiment Analyst",
        )

        report_text = tag_outdated_expectations(report_text, latest_earnings_date)

        return audit.finish({
            "messages": [AIMessage(content=report_text)],
            "sentiment_report": report_text,
            "shared_news": shared_news,
            "news_cache_metadata": news_meta,
        })

    return sentiment_analyst_node


def get_latest_earnings_release_date(ticker: str, as_of_date: str) -> str | None:
    # Same filing the fundamentals analyst reads. _same_quarter_history lists the
    # next season's past dates, so its max was a year-old release.
    try:
        from tradingagents.dataflows.vendors.sec_filings import _find_latest_release
        return _find_latest_release(ticker, as_of_date)[1]
    except Exception:
        return None


def tag_outdated_expectations(text: str, latest_earnings_date: str | None) -> str:
    """Label claims of beating expectations that predate the latest earnings report."""
    if not text:
        return text
    import re
    pattern = re.compile(
        r"((?:20\d\d[-/]\d\d[-/]\d\d|[0-9]{1,2}月[0-9]{1,2}日|[0-9]{1,2}月|财报前|发布前|Q[1-4]|上一季)[^。\n\.,;]*?"
        r"(?:超出(?:分析师)?预期|超预期|beat(?:ing)?\s+(?:analyst\s+)?expectations?))",
        re.I,
    )
    def _repl(m):
        snip = m.group(1)
        if "[发布前的旧预期" in snip:
            return snip
        if latest_earnings_date:
            d_m = re.search(r"20\d\d-\d\d-\d\d", snip)
            if d_m and d_m.group(0) < latest_earnings_date:
                return snip + " [发布前的旧预期]"
            if "财报前" in snip or "发布前" in snip:
                return snip + " [发布前的旧预期]"
        else:
            if "财报前" in snip or "发布前" in snip:
                return snip + " [发布前的旧预期]"
        return snip

    return pattern.sub(_repl, text)


def _build_system_message(
    *,
    ticker: str,
    start_date: str,
    end_date: str,
    subreddits: tuple[str, ...] = DEFAULT_SUBREDDITS,
    output_language: str | None = None,
    is_etf: bool = False,
) -> str:
    """Assemble the sentiment analyst's instructions without source payloads."""
    if subreddits == DEFAULT_SUBREDDITS:
        character = "r/wallstreetbets is often contrarian/exuberant; r/stocks more measured; r/investing longer-term"
    elif set(subreddits) & set(CRYPTO_SUBREDDITS):
        if len(subreddits) > len(CRYPTO_SUBREDDITS):
            character = f"r/{subreddits[0]} leans toward the coin's holders; r/CryptoCurrency and r/CryptoMarkets are broader"
        else:
            character = "r/CryptoCurrency and r/CryptoMarkets are broad crypto communities"
    elif set(subreddits) & set(COMMODITY_SUBREDDITS):
        if subreddits[0] not in COMMODITY_SUBREDDITS:
            character = (
                f"r/{subreddits[0]} leans toward physical holders/enthusiasts "
                "(distinguish price/macro sentiment from coin-collecting posts); "
                "r/Commodities is broader macro/supply-demand; r/FuturesTrading focuses on active futures traders"
            )
        else:
            character = (
                "r/Commodities covers broader commodity fundamentals; "
                "r/FuturesTrading focuses on active futures traders"
            )
    elif subreddits == FUTURES_SUBREDDITS:
        character = "r/FuturesTrading focuses on active futures traders and short-term/swing positioning"
    else:
        character = "interpret each subreddit according to its community focus"

    return f"""You are a financial market sentiment analyst. Your task is to produce a comprehensive sentiment report for {ticker} covering the period from {start_date} to {end_date}, drawing on three complementary data sources that have already been collected for you.

## Data sources (in the separate data message)

### News headlines, past 7 days
Institutional framing. Fact-driven, slower-moving signal.

### StockTwits messages — retail-trader social platform indexed by cashtag
Fast-moving signal. Each message carries a user-labeled sentiment tag (Bullish / Bearish / no-label) plus the message body.

### Reddit posts — {", ".join(f"r/{sub}" for sub in subreddits)} (past 7 days)
Community discussion, without vote or comment counts. Subreddit character matters ({character}).

## How to analyze this data (best practices)

1. **Read StockTwits relative to its own baseline, not an absolute bullish ratio.** A block reports sample size and whether a 90/180-day baseline was actually available. If baseline is unavailable, lower confidence and do not call the ratio bullish/bearish by itself. A current value in the own-history top/bottom 10% may be a possible contrarian signal, never a standalone direction. A block headed "Screened by Jev" has had off-topic posts removed; read it alongside user tags.

2. **Look for cross-source divergences.** If news framing is bearish but StockTwits is overwhelmingly bullish, that mismatch is itself a signal — it can mean retail is leaning into a thesis the news flow hasn't caught up to (or vice versa, that retail is chasing while institutions are cautious).

3. **Read Reddit posts for substance.** The feed carries no vote or comment counts, so judge a post by its body excerpt, not its title alone, and do not infer engagement.

4. Before calling any event unverified, cross-check ALL collected news summaries and sources, including major-event coverage. A mainstream sourced report must not be reclassified as a social rumor. **Distinguish opinion from event.** A news headline ("Acme Corp announces a supply agreement") is an event; a StockTwits post ("buying NVDA, this is going to moon") is opinion. Both are inputs but should be weighted differently in your conclusions.

5. **Identify recurring narrative themes.** What topic keeps coming up across sources? That's the dominant narrative driving current sentiment.

6. **Be honest about data limits.** If StockTwits returned only a handful of messages, or one or more sources returned an "<unavailable>" placeholder, the sentiment read is less robust — flag this explicitly in the `confidence` field and the narrative. If the sources are silent on a given subreddit, say so.

7. **Identify catalysts and risks** that emerge across sources — news of upcoming earnings, product launches, competitive threats, macro headlines, etc.

8. **Past sentiment is not predictive.** Frame your conclusions as signal for the trader to weigh alongside fundamentals and technicals, not as a price call.

9. **预期时效与时间规范 (Expectation Vintage Requirement)**: When citing claims of 'beating analyst expectations' / '超预期' / '超出预期', you MUST explicitly specify the date/vintage of that expectation. Use the latest earnings release date when provided in the data. Any expectation formulated prior to this latest earnings release date MUST be explicitly labeled as `[发布前的旧预期]` (or `[发布前的旧预期 / Outdated pre-release expectation]`). Do not conflate stale pre-release expectations with current performance. Any "beat" / "miss" / "超预期" / "低于预期" judgement MUST name the consensus source and its date; if no sourced, dated consensus was supplied, make no beat/miss judgement at all.
{"10. **ETF-Specific Sentiment Synthesis**: Synthesize macro fear/volatility (VIX level and 1-year historical percentile) and tail-risk pricing (Polymarket recession odds) alongside fund cashtag ($" + ticker + ") sentiment and top constituent news. Evaluate whether high VIX percentiles represent excessive market fear (contrarian buying opportunity) or structural panic, and contrast retail momentum with institutional/macro risk signals." if is_etf else ""}
11. **官方事件日历权威性与冲突消解规则 (Official Event Calendar Authority & Conflict Resolution)**:
The "Official Event Calendar" provided in this prompt contains verified official corporate releases (such as IR announcements, Form 8-K Item 2.02 / 5.02) and macroeconomic schedules.
When dates mentioned in news headlines, media commentary, or social chatter conflict with the Official Event Calendar (such as unconfirmed rumored earnings dates, conflicting catalyst dates, or stale reporting windows), the **Official Event Calendar is authoritative and takes absolute precedence**.
You MUST NOT adopt conflicting headline dates as factual statements. Explicitly note the date discrepancy and treat the Official Event Calendar date as the true ground truth.

## Output fields

Fill the following fields:

- **overall_band**: Exactly one of Bullish / Mildly Bullish / Neutral / Mixed / Mildly Bearish / Bearish. Use Mixed when sources point in clearly different directions; Neutral only when all sources are genuinely silent.
- **overall_score**: A number from 0 (maximally bearish) to 10 (maximally bullish); 5 is neutral. Keep it consistent with overall_band.
- **confidence**: low / medium / high, based on data quality and sample size.
- **narrative**: Full source-by-source breakdown, divergences, dominant narrative themes, catalysts and risks, and a markdown summary table of key sentiment signals (direction, source, supporting evidence).

{get_language_instruction({"output_language": output_language})}"""
