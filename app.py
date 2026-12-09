"""Ask questions about held-out citywide rental forecasts."""

from dataclasses import asdict, dataclass
import json
import os
import re

import numpy as np
import pandas as pd

from features import ROOT, FEATURES
import lightgbm as lgb

WEEKDAYS = ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"]
SEASONS = {
    "winter": [12, 1, 2], "spring": [3, 4, 5],
    "summer": [6, 7, 8], "fall": [9, 10, 11],
}
WEATHER = {"clear": [1], "mist": [2], "precipitation": [3, 4]}
QUANTILES = ["p50", "p90", "p95"]
SHORTAGE = "Station inventory and missed requests are needed to measure shortages."
UNSUPPORTED = (
    r"\b(stations?|neighbou?rhoods?|tomorrow|today|next|live|now|pricing|prices?|buy|purchase|"
    r"holiday|working\s*day|weekend|weekdays|temperature|thunderstorm|heavy|light|snow|"
    r"between|before|after|yesterday|week|20\d{2})\b|\b\d+\s*%"
)
SHORTAGE_PATTERN = r"under[ -]?supplied|shortages?|stock[ -]?outs?|unmet|idle bikes|empty docks"
DEMAND_PATTERN = r"\b(bikes?|rentals?|demand|need|peaks?|busiest)\b"
TIME_PATTERN = r"\b(\d{1,2})(?::([0-5]\d))?\s*(a\.?m\.?|p\.?m\.?)\b|\b(\d{1,2}):([0-5]\d)\b"
FALLBACK_WORDS = set(
    "a an are as at average bike bikes can city citywide could day days do demand during "
    "expect for get have highest hour hours hourly how i if in is it me many most need needed of "
    "on peak peaks please rental rentals require should show tell the there to typical want was "
    "were what when which will with would busiest autumn clear sunny mist misty cloudy fog rain "
    "rains raining rainy precipitation".split()
) | set(WEEKDAYS) | {f"{day}s" for day in WEEKDAYS} | set(SEASONS)


@dataclass(frozen=True)
class Query:
    intent: str = "demand"
    weekday: str | None = None
    hour: int | None = None
    season: str | None = None
    weather: str | None = None

    def __post_init__(self):
        if self.intent not in ("demand", "peak", "shortage", "unsupported"):
            raise ValueError("Unsupported query intent.")
        for value, allowed in ((self.weekday, WEEKDAYS), (self.season, SEASONS), (self.weather, WEATHER)):
            if value is not None and (not isinstance(value, str) or value not in allowed):
                raise ValueError("Unsupported filter.")
        if self.hour is not None and (type(self.hour) is not int or not 0 <= self.hour <= 23):
            raise ValueError("Hour must be from 0 to 23.")


def guard_question(question):
    if not question.strip() or len(question) > 300:
        raise ValueError("Ask one question of 300 characters or fewer.")
    if re.search(SHORTAGE_PATTERN, question):
        raise ValueError(SHORTAGE + " Try asking which winter hours have the highest demand.")
    if re.search(UNSUPPORTED, question):
        raise ValueError("Ask about historical citywide demand by weekday, hour, season, or weather.")


def fallback_query(question):
    question = question.lower()
    guard_question(question)
    if not re.search(DEMAND_PATTERN, question):
        raise ValueError("Ask a question about citywide rental demand or bikes needed.")

    days = [day for day in WEEKDAYS if re.search(rf"\b{day}s?\b", question)]
    seasons = [season for season in SEASONS if re.search(rf"\b{season}\b", question)]
    if re.search(r"\bautumn\b", question) and "fall" not in seasons:
        seasons.append("fall")
    weather = [
        name for name, pattern in {
            "clear": r"clear|sunny",
            "mist": r"mist(?:y)?|cloudy|fog",
            "precipitation": r"rain(?:s|ing|y)?|precipitation",
        }.items() if re.search(rf"\b(?:{pattern})\b", question)
    ]
    times = list(re.finditer(TIME_PATTERN, question))
    if any(len(values) > 1 for values in (days, seasons, weather, times)) or re.search(r"\b(or|except|without|versus|vs)\b", question):
        raise ValueError("Use at most one weekday, hour, season, and weather category.")
    hour = None
    if times:
        number, minutes, period, clock_hour, clock_minutes = times[0].groups()
        if (minutes or clock_minutes or "00") != "00":
            raise ValueError("Use whole hours, such as 8am or 08:00.")
        if period and not 1 <= int(number) <= 12:
            raise ValueError("Use a 12-hour time such as 8am or a 24-hour time such as 08:00.")
        hour = int(number) % 12 + (12 if period.startswith("p") else 0) if period else int(clock_hour)

    remainder = re.sub(TIME_PATTERN, "", question)
    if re.search(r"\d|\b(noon|midnight|morning|afternoon|evening|night)\b", remainder):
        raise ValueError("Use a whole clock hour such as 8am or 08:00.")
    if set(re.findall(r"[a-z]+", remainder)) - FALLBACK_WORDS:
        raise ValueError("The local parser supports simple citywide questions about weekday, hour, season, and weather.")
    intent = "peak" if re.search(r"\b(peak|peaks|highest|busiest|most)\b", question) else "demand"
    return Query(intent, next(iter(days), None), hour, next(iter(seasons), None), next(iter(weather), None))


def llm_query(question, api_key):
    from openai import OpenAI

    fields = {
        "intent": {"type": "string", "enum": ["demand", "peak", "shortage", "unsupported"]},
        "weekday": {"type": ["string", "null"], "enum": [*WEEKDAYS, None]},
        "hour": {"type": ["integer", "null"]},
        "season": {"type": ["string", "null"], "enum": [*SEASONS, None]},
        "weather": {"type": ["string", "null"], "enum": [*WEATHER, None]},
    }
    client = OpenAI(api_key=api_key, timeout=12, max_retries=0)
    response = client.chat.completions.create(
        model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
        messages=[
            {"role": "system", "content": (
                "Route one question about historical citywide bike rental forecasts. "
                "Use null for absent filters. Map rain to precipitation, autumn to fall, "
                "and peak demand rankings to peak. Use shortage for shortages, unmet demand, "
                "or inventory questions. Use unsupported for non-citywide, live, date-specific, "
                "non-hourly, multiple values per filter, or otherwise unrepresentable questions. "
                "Preserve every explicit constraint or mark it unsupported. Output only the tool call."
            )},
            {"role": "user", "content": question},
        ],
        tools=[{"type": "function", "function": {
            "name": "query_forecasts", "strict": True,
            "parameters": {"type": "object", "properties": fields,
                           "required": list(fields), "additionalProperties": False},
        }}],
        tool_choice={"type": "function", "function": {"name": "query_forecasts"}},
        parallel_tool_calls=False,
    )
    calls = response.choices[0].message.tool_calls or []
    if len(calls) != 1 or calls[0].function.name != "query_forecasts":
        raise ValueError("The router did not return a forecast query.")
    return Query(**json.loads(calls[0].function.arguments))


def query_forecasts(frame, query, duration_minutes, utilization):
    if query.intent == "shortage":
        raise ValueError(SHORTAGE)
    if query.intent == "unsupported":
        raise ValueError("Ask about historical citywide demand by weekday, hour, season, or weather.")
    if not np.isfinite(duration_minutes) or duration_minutes <= 0 or not 0 < utilization <= 1:
        raise ValueError("Enter a positive duration and a utilization above zero and at most 100%.")
    cohort = frame
    if query.weekday:
        cohort = cohort.loc[cohort["weekday"].eq(WEEKDAYS.index(query.weekday))]
    if query.hour is not None:
        cohort = cohort.loc[cohort["hour"].eq(query.hour)]
    if query.season:
        cohort = cohort.loc[cohort["timestamp"].dt.month.isin(SEASONS[query.season])]
    if query.weather:
        cohort = cohort.copy()
        cohort["weathersit_fc"] = WEATHER[query.weather][0]
        cohort["bad_weather_rush"] = cohort["weathersit_fc"].ge(3) * cohort["rush"]
        for column in QUANTILES:
            booster = lgb.Booster(model_file=str(ROOT / "outputs" / f"{column}.txt"))
            ratio = booster.predict(cohort[FEATURES], num_threads=2) if len(cohort) else np.array([])
            cohort[column] = np.maximum(0, ratio * (1 + cohort["mean_168"]))
        cohort[QUANTILES] = cohort[QUANTILES].cummax(axis=1)
    if cohort.empty:
        raise ValueError("No held-out hours match these filters. Try a broader question.")

    groups = cohort.groupby("hour")
    table = groups[QUANTILES].mean().join(groups.size().rename("hours_observed"))
    if query.intent == "peak":
        table = table.nlargest(5, "p95")
    table["bikes_at_mean_p95"] = np.ceil(table["p95"] * duration_minutes / 60 / utilization).astype(int)
    table.index = table.index.map(lambda hour: f"{int(hour):02d}:00")
    return table, cohort


def main():
    import streamlit as st
    from openai import OpenAIError

    st.set_page_config(page_title="Bike rental forecasts")
    st.title("Bike rental forecasts")
    st.caption("Citywide forecasts for historical hours in 2012. Day-ahead weather scenarios override the weather category and retain historical temperature, humidity and wind.")
    path = ROOT / "outputs" / "predictions.csv"

    @st.cache_data
    def load_predictions(file, modified_at):
        return pd.read_csv(file, parse_dates=["timestamp"])

    if not path.is_file():
        st.info("Run python model.py to generate the historical forecasts.")
        st.stop()
    frame = load_predictions(path, path.stat().st_mtime_ns)

    api_key = os.getenv("OPENAI_API_KEY")
    use_llm = st.checkbox("Use OpenAI to interpret the question", disabled=not api_key,
                          help="Sends only the question to OpenAI. Forecast data stay local.")
    with st.form("query"):
        question = st.text_input("Ask about citywide demand", placeholder="How many bikes do I need Friday 8am if it rains?")
        duration_minutes = st.number_input("Assumed mean trip duration (minutes)", min_value=1, value=20)
        utilization = st.number_input("Target utilization (%)", 1, 100, 50) / 100
        submitted = st.form_submit_button("Get forecast")
    if not submitted:
        return
    try:
        guard_question(question.lower())
        router = "Rules"
        if use_llm and api_key:
            try:
                query = llm_query(question, api_key)
                router = "OpenAI"
            except (OpenAIError, ValueError, TypeError):
                st.info("The OpenAI router was unavailable. Using the local parser.")
                query = fallback_query(question)
        else:
            query = fallback_query(question)
        table, cohort = query_forecasts(frame, query, duration_minutes, utilization)
    except ValueError as error:
        st.warning(str(error))
        return

    busiest = table["p95"].idxmax()
    row = table.loc[busiest]
    st.write(f"At **{busiest}**, the mean of the P95 forecasts is **{row.p95:.0f} rentals per hour**. "
             f"Bikes = ceil({row.p95:.2f} rentals/hour × {duration_minutes}/60 hours ÷ {utilization:.0%} utilization) = **{int(row.bikes_at_mean_p95)} bikes** "
             f"across the city, based on {int(row.hours_observed)} matching historical hours.")
    if row.hours_observed < 5:
        st.caption("Few historical matches. Treat this estimate as exploratory.")
    st.caption("Each chart value averages per-hour quantile forecasts across matching dates. "
               "The rain scenario sets weather code 3 (light precipitation). "
               "The P95 model fell short of its nominal coverage in backtesting. "
               "Use the bike count as a planning estimate.")
    st.bar_chart(table[QUANTILES].sort_index(), stack=False, y_label="Rentals per hour")
    st.dataframe(table.round(1))
    with st.expander("Query and matching historical rows"):
        st.json({**asdict(query), "router": router, "duration_minutes": duration_minutes, "target_utilization": utilization})
        st.dataframe(cohort[["timestamp", "weathersit", "weathersit_fc", "cnt", *QUANTILES]])


if __name__ == "__main__":
    main()
