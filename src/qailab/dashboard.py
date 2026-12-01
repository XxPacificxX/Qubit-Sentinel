"""Read and explore local Qubit Sentinel experiment outputs."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import streamlit as st

from qailab.files import checked_directory, read_local

LIMIT = 16 * 1024 * 1024


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", type=Path, default=Path("results"))
    args = parser.parse_args()
    st.set_page_config(page_title="Qubit Sentinel", layout="wide")
    st.title("Qubit Sentinel")
    try:
        root = checked_directory(args.results)
    except (OSError, ValueError):
        st.info("Run a Qubit Sentinel command to populate the local results directory.")
        return
    choices = {
        "Quantum error correction": sorted(root.glob("qec/*.json")),
        "Circuit fidelity": sorted(root.glob("noise/results_*.json")),
        "Cryptographic inventory and migration": sorted(root.glob("pqc*/findings.json")),
        "Cryptography benchmarks": sorted(root.glob("bench/*.json")),
    }
    tab = st.sidebar.radio("Track", tuple(choices))
    if tab is None:
        return
    st.header(tab)
    selected = st.selectbox("Result", choices[tab], format_func=lambda path: path.relative_to(root).as_posix())
    if selected is None:
        st.info("No saved results for this track.")
        return
    data = read_local(root, selected.relative_to(root), LIMIT)
    if data is None:
        st.error("The result is unreadable or exceeds 16 MiB.")
        return
    try:
        report = json.loads(data)
    except ValueError:
        st.error("Invalid JSON report.")
        return
    if tab == "Quantum error correction":
        rows = [{k: item[k]["logical_error_rate"] for k in ("no_decoding", "pymatching", "neural")}
                for item in report["evaluations"]]
        st.line_chart(rows)
        st.dataframe([{"distance": item.get("distance", report["config"]["distance"]), "physical error rate": item["p"],
                       **row} for item, row in zip(report["evaluations"], rows)])
    elif tab == "Circuit fidelity":
        st.bar_chart([{"model": label, "MAE": report[label]["mae"]}
                      for label in ("esp_raw", "esp_calibrated", "gradient_boosting")], x="model", y="MAE")
    elif tab == "Cryptographic inventory and migration":
        summary = report.get("migration", {})
        st.metric("Qailab indicator score", summary.get("score"))
        st.dataframe([{key: entry.get(key) for key in ("file", "line", "family", "category", "risk", "suppression")}
                      for entry in report["findings"]])
    else:
        rows = [{"algorithm": record["algorithm"], "operation": name, **metric}
                for record in report["measurements"] for name, metric in record["operations"].items()]
        st.dataframe(rows)
    st.download_button("Download JSON", data=data, file_name=selected.name, mime="application/json")
    with st.expander("Report details"):
        st.json(report)


if __name__ == "__main__":
    main()
