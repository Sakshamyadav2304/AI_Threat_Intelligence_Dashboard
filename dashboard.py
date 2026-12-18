# Main Streamlit app for the AI-Based Threat Intelligence Dashboard.
# Run with: streamlit run dashboard.py

import os
from datetime import timedelta
import joblib
import pandas as pd
import plotly.express as px
import streamlit as st
import folium
from folium.plugins import MarkerCluster
from streamlit_folium import st_folium

from preprocessing import load_and_prepare, clean_text
from anomaly_detection import daily_counts, zscore_anomalies, isolation_forest_anomalies
from nlp_classifier import train_classifier

st.set_page_config(
    page_title="AI-Based Threat Intelligence Dashboard",
    layout="wide",
    menu_items={
        "Get help": None,
        "Report a bug": None,
        "About": "AI-Based Threat Intelligence Dashboard built on synthetic OSINT-style data. "
        "Developed by Saksham Yadav.",
    },
)

SEVERITY_ORDER = ["Low", "Medium", "High", "Critical"]
SEVERITY_COLORS = {"Low": "#83c9ff", "Medium": "#0068c9", "High": "#ffabab", "Critical": "#ff2b2b"}
BAR_COLOR = ["#83c9ff"]
# hides the Plotly toolbar on all charts
CHART_CONFIG = {"displayModeBar": False}
EXAMPLES = [
    "Suspicious movement detected near border post.",
    "Phishing emails sent to government staff.",
    "Unidentified drone seen near airport.",
]


# data and model loading
@st.cache_data
def get_data():
    # create the dataset if it does not exist yet
    if not os.path.exists("threat_reports.csv"):
        from data_generator import generate_dataset
        generate_dataset().to_csv("threat_reports.csv", index=False)
    return load_and_prepare("threat_reports.csv")


@st.cache_resource
def get_model():
    # train and save the model if it does not exist yet
    if not os.path.exists("category_classifier.joblib"):
        model = train_classifier(get_data())
        joblib.dump(model, "category_classifier.joblib")
    return joblib.load("category_classifier.joblib")


@st.cache_data
def get_daily_anomalies():
    # anomaly detection runs once on the full dataset
    daily = daily_counts(get_data())
    daily = zscore_anomalies(daily)
    daily = isolation_forest_anomalies(daily)
    return daily


def fill_example(text):
    # puts the example sentence into the text area
    st.session_state["report_text"] = text


df = get_data()
model = get_model()

# sidebar
page = st.sidebar.radio("Page", ["Threat Dashboard", "Live Threat Classifier"])
st.sidebar.divider()

if page == "Threat Dashboard":
    st.sidebar.header("Filters", anchor=False)

    # each filter sits in its own container, so showing or hiding a multiselect
    # does not move the date input below it
    cat_box = st.sidebar.container()
    sev_box = st.sidebar.container()

    all_categories = sorted(df["category"].unique())
    if cat_box.checkbox("All categories", value=True):
        categories = all_categories
    else:
        categories = cat_box.multiselect("Select categories", all_categories, placeholder="Choose categories")

    if sev_box.checkbox("All severities", value=True):
        severities = SEVERITY_ORDER
    else:
        severities = sev_box.multiselect("Select severities", SEVERITY_ORDER, placeholder="Choose severities")

    # date range filter
    min_date = df["date"].min()
    max_date = df["date"].max()
    date_range = st.sidebar.date_input(
        "Date Range", (min_date, max_date), min_value=min_date, max_value=max_date, key="date_range"
    )
    # date_input returns only one date until the end date is also picked
    dates_ok = len(date_range) == 2
    if dates_ok:
        start_date, end_date = date_range
else:
    st.sidebar.caption("Type a report to see its predicted category.")

# page 1: Threat Dashboard
if page == "Threat Dashboard":
    st.title("AI-Based Threat Intelligence Dashboard", anchor=False)
    st.caption("Synthetic OSINT-style threat intelligence analysis dashboard")

    tab1, tab2 = st.tabs(["Threat Overview", "Anomaly Detection"])

    # tab 1: Threat Overview
    with tab1:
        if not dates_ok:
            st.info("Please select an end date in the sidebar date range.")
        elif len(categories) == 0:
            st.info("Select at least one category.")
        elif len(severities) == 0:
            st.info("Select at least one severity.")
        else:
            # category and severity filter first, then the date range
            base = df[df["category"].isin(categories) & df["severity"].isin(severities)]
            filtered = base[(base["date"] >= start_date) & (base["date"] <= end_date)]

            if filtered.empty:
                st.warning("No reports match the selected filters.")
            else:
                # last 7 days of the selected range compared with the 7 days before
                last7 = filtered[filtered["date"] > end_date - timedelta(days=7)]
                prev7 = base[
                    (base["date"] > end_date - timedelta(days=14))
                    & (base["date"] <= end_date - timedelta(days=7))
                ]

                # overview metrics
                c1, c2, c3, c4 = st.columns(4)
                c1.metric("Total Reports", len(filtered))
                c2.metric("High/Critical Reports", int(filtered["severity"].isin(["High", "Critical"]).sum()))
                c3.metric("Critical Reports", int((filtered["severity"] == "Critical").sum()))
                c4.metric("Last 7 Days", len(last7), delta=len(last7) - len(prev7))

                st.divider()

                # category chart, horizontal with the largest bar on top
                st.subheader("Threat Reports by Category", anchor=False)
                cat_counts = filtered["category"].value_counts().reset_index()
                cat_counts.columns = ["category", "count"]
                fig = px.bar(
                    cat_counts,
                    x="count",
                    y="category",
                    orientation="h",
                    text="count",
                    labels={"category": "", "count": "Reports"},
                    color_discrete_sequence=BAR_COLOR,
                )
                fig.update_traces(textposition="outside", cliponaxis=False)
                # height grows with the number of bars so 1 or 8 categories both look right
                fig.update_layout(
                    yaxis={"categoryorder": "total ascending"},
                    height=max(200, 50 * len(cat_counts) + 80),
                    bargap=0.3,
                    margin=dict(t=20, r=40),
                )
                st.plotly_chart(fig, use_container_width=True, config=CHART_CONFIG)

                st.divider()

                # severity donut chart
                st.subheader("Threat Reports by Severity", anchor=False)
                # reindex keeps the order Low, Medium, High, Critical
                sev_counts = filtered["severity"].value_counts().reindex(SEVERITY_ORDER)
                sev_counts = sev_counts.dropna().astype(int).reset_index()
                sev_counts.columns = ["severity", "count"]
                fig2 = px.pie(
                    sev_counts,
                    names="severity",
                    values="count",
                    hole=0.4,
                    color="severity",
                    color_discrete_map=SEVERITY_COLORS,
                )
                fig2.update_traces(sort=False, textinfo="percent", textposition="inside")
                fig2.update_layout(
                    height=320,
                    margin=dict(t=20, b=20),
                    legend=dict(orientation="v", x=1, y=0.5, yanchor="middle"),
                )
                st.plotly_chart(fig2, use_container_width=True, config=CHART_CONFIG)

                st.divider()

                # map with clustered markers coloured by severity
                st.subheader("Threat Locations", anchor=False)
                m = folium.Map()
                # fit the view to all 8 locations so no city is cut off
                m.fit_bounds([[df["lat"].min(), df["lon"].min()], [df["lat"].max(), df["lon"].max()]])
                cluster = MarkerCluster().add_to(m)
                marker_colors = {"Low": "green", "Medium": "orange", "High": "red", "Critical": "darkred"}
                for _, row in filtered.iterrows():
                    popup_text = (
                        f"<b>{row['category']}</b><br>"
                        f"Severity: {row['severity']}<br>"
                        f"Location: {row['location']}<br>"
                        f"Time: {row['timestamp']}<br>"
                        f"{row['report_text']}"
                    )
                    folium.CircleMarker(
                        location=[row["lat"], row["lon"]],
                        radius=6,
                        color=marker_colors[row["severity"]],
                        fill=True,
                        fill_opacity=0.7,
                        popup=folium.Popup(popup_text, max_width=300),
                    ).add_to(cluster)
                # returned_objects=[] stops the app from rerunning on every map click
                st_folium(m, height=420, use_container_width=True, returned_objects=[])

                st.divider()

                # 5 latest critical reports
                st.subheader("Recent Critical Alerts", anchor=False)
                critical = filtered[filtered["severity"] == "Critical"].sort_values("timestamp", ascending=False)
                if critical.empty:
                    st.info("No critical reports for the selected filters.")
                else:
                    st.dataframe(
                        critical[["timestamp", "location", "category", "report_text"]].head(5),
                        hide_index=True,
                        use_container_width=True,
                    )

                # filtered reports with search and download
                with st.expander("View Reports"):
                    keyword = st.text_input("Search in report text", placeholder="Example: drone")
                    shown = filtered[["timestamp", "category", "location", "severity", "report_text"]]
                    if keyword.strip() != "":
                        shown = shown[shown["report_text"].str.contains(keyword.strip(), case=False, regex=False)]

                    st.write(f"Showing {len(shown)} of {len(filtered)} reports")
                    st.dataframe(shown, hide_index=True, use_container_width=True)
                    st.download_button(
                        "Download CSV",
                        data=shown.to_csv(index=False),
                        file_name="threat_reports_filtered.csv",
                        mime="text/csv",
                    )

    # tab 2: Anomaly Detection
    with tab2:
        st.caption("Uses the full daily report data. Only the date range filter applies.")
        if not dates_ok:
            st.info("Please select an end date in the sidebar date range.")
        else:
            # results come from the full dataset, then only the date range is applied
            daily_all = get_daily_anomalies()
            daily = daily_all[
                (daily_all["date"] >= pd.Timestamp(start_date)) & (daily_all["date"] <= pd.Timestamp(end_date))
            ]
            anomalies = daily[daily["is_anomaly_zscore"] | daily["is_anomaly_iforest"]]

            a1, a2, a3 = st.columns(3)
            a1.metric("Z-score Anomalies", int(daily["is_anomaly_zscore"].sum()))
            a2.metric("Isolation Forest Anomalies", int(daily["is_anomaly_iforest"].sum()))
            a3.metric("Flagged by Both", int((daily["is_anomaly_zscore"] & daily["is_anomaly_iforest"]).sum()))
            st.caption(
                "Z-score: flags a day whose report count is more than 2 standard deviations "
                "away from the average of the previous 7 days."
            )
            st.caption(
                "Isolation Forest: an unsupervised ML model that flags days with an unusual "
                "combination of report count and average severity."
            )

            # day with the most reports in the selected range
            busiest = daily.loc[daily["report_count"].idxmax()]
            st.write(
                f"Highest activity: {int(busiest['report_count'])} reports on {busiest['date'].strftime('%Y-%m-%d')}"
            )

            # thin line for all days, red markers only on anomalous days
            fig3 = px.line(
                daily,
                x="date",
                y="report_count",
                title="Daily Report Trend",
                labels={"date": "Date", "report_count": "Reports"},
                color_discrete_sequence=BAR_COLOR,
            )
            fig3.update_traces(line=dict(width=1.5))
            fig3.add_scatter(
                x=anomalies["date"],
                y=anomalies["report_count"],
                mode="markers",
                marker=dict(color="red", size=9),
                name="Anomaly",
            )
            fig3.update_layout(height=350, margin=dict(t=40))
            st.plotly_chart(fig3, use_container_width=True, config=CHART_CONFIG)
            st.caption("Red markers show days with unusual report activity.")

            with st.expander("View Anomalous Days"):
                anomaly_table = pd.DataFrame(
                    {
                        "Date": anomalies["date"].dt.strftime("%Y-%m-%d"),
                        "Reports": anomalies["report_count"],
                        "Avg Severity": anomalies["avg_severity"].round(2),
                        "Z-score Flag": anomalies["is_anomaly_zscore"].map({True: "Yes", False: "No"}),
                        "Isolation Forest Flag": anomalies["is_anomaly_iforest"].map({True: "Yes", False: "No"}),
                    }
                )
                st.dataframe(anomaly_table, hide_index=True, use_container_width=True)

# page 2: Live Threat Classifier
else:
    st.title("Live Threat Classifier", anchor=False)
    st.caption("Enter a threat report and the trained model will predict its category.")

    # example buttons, clicking one fills the text area
    st.write("Try an example:")
    b1, b2, b3 = st.columns(3)
    b1.button(EXAMPLES[0], on_click=fill_example, args=(EXAMPLES[0],))
    b2.button(EXAMPLES[1], on_click=fill_example, args=(EXAMPLES[1],))
    b3.button(EXAMPLES[2], on_click=fill_example, args=(EXAMPLES[2],))

    user_text = st.text_area(
        "Threat Report", key="report_text", placeholder="Example: Suspicious movement detected near border post."
    )
    if st.button("Classify Threat"):
        if user_text.strip() == "":
            st.warning("Please enter a threat report first.")
        else:
            probs = model.predict_proba([clean_text(user_text)])[0]
            best = probs.argmax()
            pred, prob = model.classes_[best], probs[best]
            st.success(f"Predicted Category: {pred}")
            st.info(f"Confidence: {prob * 100:.2f}%")
            if prob < 0.5:
                st.warning("Low confidence: this text is not very similar to the reports the model was trained on.")

            # top 3 categories as a small horizontal bar chart
            top3 = pd.DataFrame({"Category": model.classes_, "Probability": probs * 100})
            top3 = top3.sort_values("Probability", ascending=False).head(3)
            fig4 = px.bar(
                top3,
                x="Probability",
                y="Category",
                orientation="h",
                title="Top 3 Categories",
                labels={"Probability": "Probability (%)", "Category": ""},
                text_auto=".2f",
                color_discrete_sequence=BAR_COLOR,
            )
            fig4.update_layout(
                yaxis={"categoryorder": "total ascending"}, height=380, margin=dict(t=40)
            )
            st.plotly_chart(fig4, use_container_width=True, config=CHART_CONFIG)
