import pandas as pd
import plotly.express as px
import streamlit as st

st.set_page_config(page_title="Administrator · Baka Naman May Bakante", page_icon="📊", layout="wide")
import db  # noqa: E402

st.title("Administrator view")

# ---------- password ----------
try:
    password = st.secrets["admin_password"]
except Exception:
    password = None
if password is None:
    st.error("No admin password is set. Add admin_password to .streamlit/secrets.toml (local) "
             "or to the app's Secrets on Streamlit Community Cloud.")
    st.stop()
if st.text_input("Admin password", type="password") != password:
    st.info("Enter the administrator password to continue.")
    st.stop()


@st.cache_resource(ttl=600 if db.LIVE else None, show_spinner="Preparing the analytics...")
def admin_tables():
    """Everything on this page except the reservations, computed once and shared by all admins.
    The data never change while the app runs, so there is no need to recompute them on every click."""
    spaces, fc, occ = db.load_all()
    names = spaces.set_index("space_id")["name"]
    cap = spaces.set_index("space_id")["capacity"]

    # Daytime intervals (8 AM to 8 PM), as in the paper's utilization indicators
    day = occ[(occ["ts"].dt.hour >= 8) & (occ["ts"].dt.hour < 20)].copy()
    day["share"] = day["count_detector"] / day["space_id"].map(cap)
    day["room"] = day["space_id"].map(names)
    day["hour"], day["weekday"] = day["ts"].dt.hour, day["ts"].dt.day_name().str[:3]

    summary = day.groupby("room").agg(avg_share=("share", "mean"), peak_people=("count_detector", "max"),
                                      full_80=("share", lambda s: (s >= 0.8).mean())).reset_index()

    heat = {}
    for sp, r in day.groupby("space_id"):
        h = r.pivot_table(index="weekday", columns="hour", values="share", aggfunc="mean")
        heat[sp] = h.reindex([d for d in ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"] if d in h.index])

    hourly = day.groupby(["room", "hour"])["share"].mean().reset_index()
    peaks = hourly.sort_values("share", ascending=False).groupby("room").head(2).sort_values(["room", "hour"])
    peaks["Time"] = peaks["hour"].map(lambda h: f"{pd.Timestamp(f'{h}:00'):%I %p}".lstrip("0") + " to "
                                      + f"{pd.Timestamp(f'{(h + 1) % 24}:00'):%I %p}".lstrip("0"))

    quality = occ.groupby("space_id").agg(intervals=("ts", "size"),
                                          missing=("count_true", lambda s: s.isna().mean()),
                                          days=("ts", lambda t: t.dt.normalize().nunique()))
    quality["at_capacity"] = (occ["count_true"] >= occ["space_id"].map(cap)).groupby(occ["space_id"]).mean()
    quality.index = quality.index.map(names)

    truth = occ[["space_id", "ts", "count_true"]]          # the forecasts already carry their split
    acc = fc.merge(truth, on=["space_id", "ts"])
    acc = acc[(acc["split"] == "test") & (acc["ts"].dt.hour >= 8) & (acc["ts"].dt.hour < 20)]
    acc = acc.dropna(subset=["count_true"])
    acc["abs_err"] = (acc["yhat"] - acc["count_true"]).abs()
    acc["covered"] = acc["count_true"] <= acc["yhat_upper"]
    mae = acc.groupby(["space_id", "model"])["abs_err"].mean().unstack()
    mae.index = mae.index.map(names)
    covered = acc.groupby("model")["covered"].mean()
    return dict(spaces=spaces, names=names, summary=summary, heat=heat, peaks=peaks, quality=quality,
                mae=mae, covered=covered)


as_of = db.as_of_picker()
db.as_of_banner(as_of)
t = admin_tables()
names = t["names"]

# ---------- 1. Average use per room ----------
st.subheader("Average use per room (8 AM to 8 PM)")
summary = t["summary"]
fig = px.bar(summary, x="room", y="avg_share", labels={"avg_share": "Average share of capacity", "room": ""},
             text=summary["avg_share"].map("{:.0%}".format))
fig.update_layout(height=320, yaxis_tickformat=".0%", margin=dict(l=10, r=10, t=10, b=10))
st.plotly_chart(fig)
st.dataframe(summary.rename(columns={"room": "Room", "avg_share": "Average share", "peak_people": "Peak people",
                                     "full_80": "Intervals at 80%+"}).style.format(
    {"Average share": "{:.1%}", "Intervals at 80%+": "{:.1%}", "Peak people": "{:.0f}"}), hide_index=True)

# ---------- 2. Hour-by-weekday heatmap ----------
st.subheader("When is each room busy?")
room = st.selectbox("Room", t["spaces"]["space_id"], format_func=lambda s: names[s])
if room in t["heat"]:
    fig = px.imshow(t["heat"][room], color_continuous_scale="YlOrRd", zmin=0, zmax=1, aspect="auto",
                    labels=dict(x="Hour of day", y="", color="Share of capacity"))
    fig.update_layout(height=300, margin=dict(l=10, r=10, t=10, b=10))
    st.plotly_chart(fig)
else:
    st.info("No daytime counts for this room yet.")
if room in ["S4", "S5", "S6"]:
    st.caption("SDU dates are synthetic (the dataset hides real dates), so weekdays for this room are not real weekdays.")

# ---------- 3. Peak periods ----------
st.subheader("Peak periods")
st.dataframe(t["peaks"][["room", "Time", "share"]].rename(columns={"room": "Room", "share": "Average share"})
             .style.format({"Average share": "{:.0%}"}), hide_index=True)

# ---------- 4. Data quality ----------
st.subheader("Data quality")
st.dataframe(t["quality"].rename(columns={"intervals": "15-min intervals", "missing": "Missing", "days": "Days",
                                          "at_capacity": "At or above capacity"}).style.format(
    {"Missing": "{:.1%}", "At or above capacity": "{:.1%}"}))

# ---------- 5. Forecast accuracy ----------
st.subheader("Forecast accuracy on the test days")
if t["mae"].empty:
    st.info("Forecast accuracy needs true (hand-checked) counts, which live cameras do not provide. "
            "It is shown for the recorded test days only.")
else:
    st.write("Mean absolute error (people per 15-minute interval), forecasts made from camera-like counts:")
    st.dataframe(t["mae"].style.format("{:.2f}"))
    st.caption("lgbm_det_15min / 30min / 60min: LightGBM 15, 30 and 60 minutes ahead. prophet_det: Prophet, "
               "used beyond 60 minutes. Share of true counts at or below the cautious forecast: "
               + ", ".join(f"{m} {v:.0%}" for m, v in t["covered"].items()) + ".")

# ---------- 6. Soft reservations ----------
st.subheader("Soft reservations")
res = db.get_reservations()
if res.empty:
    st.write("No soft reservations.")
else:
    shown = res.assign(Room=res["space_id"].map(names)).groupby("Room").agg(
        reservations=("space_id", "size"), first=("start_ts", "min"), last=("end_ts", "max"))
    st.dataframe(shown)
st.caption("Each recommendation adds one soft reservation for its top room for one hour, so later students "
           "see that room as one person fuller. Clear them after a load test or a demonstration.")
if st.button("Clear soft reservations", type="secondary"):
    db.clear_reservations()
    st.rerun()
