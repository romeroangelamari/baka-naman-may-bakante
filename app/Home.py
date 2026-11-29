import streamlit as st

st.set_page_config(page_title="Baka Naman May Bakante", page_icon="🪑", layout="wide")
import db  # noqa: E402  (after set_page_config)

st.title("Baka Naman May Bakante")
st.subheader("Find a study space that will still have room when you get there.")
as_of = db.as_of_picker()
db.as_of_banner(as_of)

spaces, fc, occ = db.load_all()
if db.LIVE:
    st.write(f"This dashboard covers **{len(spaces)} study spaces** with live room cameras. It shows how full each "
             "room is now, forecasts how full it will be, and recommends rooms for your study session.")
else:
    st.write(
        f"This dashboard covers **{len(spaces)} study spaces**. It replays recorded occupancy data, "
        "forecasts how full each room will be, and recommends rooms for your study session."
    )
c1, c2, c3 = st.columns(3)
with c1:
    st.markdown("#### For students")
    st.write("See how full each room is now, how full it is expected to be, and get three room suggestions "
             "for your time, activity and preferences.")
    st.page_link("pages/1_Student.py", label="Open the student page", icon="🎓")
with c2:
    st.markdown("#### For administrators")
    st.write("See usage patterns by hour and weekday, peak periods, data quality and forecast accuracy. "
             "Password required.")
    st.page_link("pages/2_Administrator.py", label="Open the administrator page", icon="📊")
with c3:
    st.markdown("#### Try the people counter")
    st.write("Upload any photo or video, or take a picture with your camera, and the selected detector "
             "(YOLO26n) counts the people in it.")
    st.page_link("pages/3_Camera_demo.py", label="Open the camera demo", icon="🎥")

if db.LIVE:
    st.info("Room counts come from ESP32-CAM pictures counted by YOLO26n once a minute. "
            "The pictures are deleted right after counting; only the numbers are kept.")
else:
    st.info("Use **Simulated clock** in the sidebar to choose the moment you want to see. "
            "Room counts are simulated camera counts made from public datasets (ROBOD and SDU).")

# ---------- Data sources ----------
st.divider()
st.markdown("#### Data sources")
st.caption(
    "**S1–S3: ROBOD**, Room-level Occupancy and Building Operation Dataset, National University of Singapore.  \n"
    "Z. D. Tekler, E. Ono, Y. Peng *et al.*, “ROBOD, room-level occupancy and building operation dataset,” "
    "*Build. Simul.*, vol. 15, no. 12, pp. 2127–2137, 2022, "
    "doi: [10.1007/s12273-022-0925-9](https://doi.org/10.1007/s12273-022-0925-9). "
    "Data: [figshare](https://doi.org/10.6084/m9.figshare.19234530.v7)."
)
st.caption(
    "**S4–S6: SDU** smart-building dataset, University of Southern Denmark.  \n"
    "J. H. Schwee *et al.*, “Room-level occupant counts and environmental quality from heterogeneous "
    "sensing modalities in a smart building,” *Sci. Data*, vol. 6, 2019, "
    "doi: [10.1038/s41597-019-0274-4](https://doi.org/10.1038/s41597-019-0274-4)."
)
st.caption("These are recorded public datasets, replayed for demonstration. They are not live data from any "
           "university campus, and the room names are labels for this study.")
