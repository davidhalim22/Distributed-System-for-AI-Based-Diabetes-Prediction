"""Start the pipeline from the browser (runs `python run_all.py <stage>` in the background)."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import streamlit as st

from app import services, ui

ui.page_setup("Run Experiments", "All courses")

st.session_state.setdefault("job", None)
job = st.session_state["job"]
running = job is not None and job["process"].poll() is None

stage = st.selectbox("Stage", list(services.STAGE_DESCRIPTIONS))
st.caption(services.STAGE_DESCRIPTIONS[stage])

left, right = st.columns(2)
run_id = left.text_input("Main run id", value="stability_full")
iterations = int(right.number_input("Iterations of the main run", min_value=1, max_value=200, value=50, step=1))
overwrite = st.checkbox("Run the main run again even if it exists", value=False)
quick = st.checkbox("Shorter distributed benchmark (1 repeat, 3 and 10 iterations)", value=False)
skip_pathway = st.checkbox("Skip the steps that need internet (pathway enrichment)", value=False)
if stage in ("distributed", "all"):
    st.caption("Needs Docker Desktop running. Stopping the job does not stop containers; run `docker compose down`.")

start, stop = st.columns(2)
dataset_ready = services.dataset_summary() is not None
if start.button("Start", disabled=running or not dataset_ready):
    process, log_path = services.start_job(stage, run_id, iterations, overwrite, quick, skip_pathway)
    st.session_state["job"] = {"process": process, "log": log_path, "stage": stage, "finished_seen": False}
    st.rerun()
if stop.button("Stop", disabled=not running):
    services.stop_job(job["process"])
    st.rerun()
if not dataset_ready:
    st.error("Dataset file not found. Place GSE38642_final.csv in data/processed/.")


@st.fragment(run_every=2 if running else None)
def live_log():
    current = st.session_state["job"]
    if current is None:
        st.info("No job started in this session.")
        return
    code = current["process"].poll()
    if code is None:
        st.write(f"Running stage **{current['stage']}** ...")
    else:
        (st.success if code == 0 else st.error)(f"Stage **{current['stage']}** finished with exit code {code}.")
    st.code(services.read_log_tail(current["log"]), language="text")
    if code is not None and not current["finished_seen"]:
        current["finished_seen"] = True
        st.rerun()                    # refresh the page so the Start button is enabled again


live_log()

st.subheader("Earlier logs")
logs = services.list_logs()
if logs:
    chosen = st.selectbox("Log file", logs, format_func=lambda path: path.name)
    st.code(services.read_log_tail(chosen, max_lines=400), language="text")
else:
    st.caption("No logs yet.")