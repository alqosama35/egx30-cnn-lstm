"""Thin Gradio UI for the saved-run demo (WP-E).

Run from the repository root::

    .venv/bin/python -m app.demo

The app loads saved weights and the stored scaler through
:mod:`app.predict`; it never trains, never writes a file and never contacts an
external service. Telemetry is disabled both through the environment variable
and the ``Blocks`` constructor, and the server is launched with ``share=False``
so it only binds a local address.
"""

from __future__ import annotations

import os

# Must be set before importing Gradio so no analytics thread starts.
os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")

from pathlib import Path  # noqa: E402

import gradio as gr  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from app.predict import (  # noqa: E402
    INPUT_COLUMNS,
    build_forecast_figure,
    fill_window,
    list_runs,
    predict_next_close,
    suggest_end_date,
)

_REPO_ROOT = Path(__file__).resolve().parents[1]
_DEFAULT_RESULTS = _REPO_ROOT / "results"
_DEFAULT_CSV = _REPO_ROOT / "data" / "raw" / "EGX_30_Historical_Data.csv"
_DEFAULT_RUN = "results/cnn_lstm_m21_s0"

#: Exact wording required by the README demo section (WP-E, risk R10).
BANNER = (
    "Research demo, not trading advice; this model scores worse than "
    "persistence on the EGX test period"
)

_HELP = (
    "The model input is Open, High, Low, Medium, Vol. and Change %. "
    "Medium is computed as (High + Low) / 2. Close is optional and is used only "
    "for the plot and the persistence value; a delta-target run also needs it to "
    "reconstruct the price. Values are in EGX 30 price units; Vol. is in millions."
)


def _empty_table(m: int = 21) -> pd.DataFrame:
    """Return a blank editable table with the demo's six columns."""
    return pd.DataFrame(
        {name: [float("nan")] * m for name in INPUT_COLUMNS},
        columns=list(INPUT_COLUMNS),
    )


def _initial_sample(csv_path: Path, m: int = 21):
    """Load the suggested dataset window, or return ``None`` if unavailable."""
    try:
        end_date = suggest_end_date(csv_path)
        return fill_window(csv_path, end_date, m=m), end_date
    except (OSError, ValueError):
        return None, ""


def build_demo(
    results_dir: str | Path | None = None,
    csv_path: str | Path | None = None,
) -> gr.Blocks:
    """Build (but do not launch) the Gradio Blocks object."""
    results_dir = Path(results_dir) if results_dir is not None else _DEFAULT_RESULTS
    csv_path = Path(csv_path) if csv_path is not None else _DEFAULT_CSV

    runs = list_runs(results_dir)
    default_run = _DEFAULT_RUN if _DEFAULT_RUN in runs else (runs[0] if runs else None)

    sample, suggested_date = _initial_sample(csv_path)
    initial_table = sample.window if sample is not None else _empty_table()

    def on_fill(end_date):
        try:
            filled = fill_window(csv_path, end_date, m=21)
        except (OSError, ValueError) as exc:
            return gr.update(), f"Could not fill the table: {exc}", {}
        actual = filled.actual_next_close
        message = (
            f"Filled {len(filled.dates)} rows from {filled.dates[0]} to "
            f"{filled.dates[-1]}."
        )
        if actual is not None:
            message += f" Actual next close is known ({actual:,.2f})."
        state = {
            "dates": list(filled.dates),
            "next_date": filled.next_date,
            "actual": actual,
        }
        return filled.window, message, state

    def on_predict(run_name, table, state):
        if not run_name:
            return (
                "No saved run is available. Generate one with "
                "`python -m src.run_experiment` first.",
                "",
                None,
            )
        run_dir = Path(run_name)
        if not run_dir.is_absolute():
            run_dir = _REPO_ROOT / run_dir
        try:
            result = predict_next_close(run_dir, table)
        except (FileNotFoundError, OSError, RuntimeError, ValueError) as exc:
            return f"**Prediction failed:** {exc}", "", None

        lines = [f"Predicted next close: **{result.prediction:,.2f}**"]
        if result.persistence is not None:
            lines.append(
                f"Persistence (today's close): **{result.persistence:,.2f}**"
            )
        else:
            lines.append(
                "Persistence (today's close): not available (paste a Close value)"
            )
        if result.target_mode == "delta":
            lines.append(
                "This run predicts the next-day change and adds it to the last "
                "close."
            )

        if result.warnings:
            warnings = "\n\n".join(result.warnings)
        else:
            warnings = "Inputs are inside the training range stored in scaler.json."

        figure = None
        state = state or {}
        try:
            close_column = (
                table["Close"].to_numpy(dtype=float)
                if isinstance(table, pd.DataFrame) and "Close" in table.columns
                else np.array([])
            )
            if close_column.size == result.window_size and np.isfinite(
                close_column
            ).all():
                dates = state.get("dates") or [
                    str(index + 1) for index in range(result.window_size)
                ]
                if len(dates) != result.window_size:
                    dates = [str(index + 1) for index in range(result.window_size)]
                figure = build_forecast_figure(
                    dates,
                    close_column,
                    state.get("next_date"),
                    result.prediction,
                    state.get("actual"),
                )
        except (ValueError, KeyError):
            figure = None

        return "\n\n".join(lines), warnings, figure

    with gr.Blocks(
        analytics_enabled=False, title="EGX 30 next-close demo"
    ) as demo:
        gr.Markdown(BANNER)
        gr.Markdown(_HELP)

        sample_state = gr.State({})
        with gr.Row():
            with gr.Column(scale=1):
                run_dropdown = gr.Dropdown(
                    choices=runs,
                    value=default_run,
                    label="Saved run",
                    info="Runs with a saved weights.keras under results/",
                )
                end_date = gr.Textbox(
                    value=suggested_date,
                    label="Test-period end date (YYYY-MM-DD)",
                    placeholder="e.g. 2026-05-04",
                )
                fill_button = gr.Button("Fill with the last 21 days of the dataset")
                fill_status = gr.Markdown(
                    "Press the button to load a real window, or type values."
                )
            with gr.Column(scale=2):
                table = gr.Dataframe(
                    value=initial_table,
                    headers=list(INPUT_COLUMNS),
                    datatype=["number"] * len(INPUT_COLUMNS),
                    row_count=21,
                    column_count=len(INPUT_COLUMNS),
                    type="pandas",
                    label="Input window (21 rows, oldest first)",
                    interactive=True,
                )

        predict_button = gr.Button("Predict next close", variant="primary")
        with gr.Row():
            result_box = gr.Markdown()
            warning_box = gr.Markdown()
        plot_box = gr.Plot(label="Input closes and forecast")

        fill_button.click(
            fn=on_fill,
            inputs=[end_date],
            outputs=[table, fill_status, sample_state],
        )
        predict_button.click(
            fn=on_predict,
            inputs=[run_dropdown, table, sample_state],
            outputs=[result_box, warning_box, plot_box],
        )

    return demo


def main() -> None:
    """Launch the demo on localhost with sharing and telemetry disabled."""
    build_demo().launch(share=False)


if __name__ == "__main__":
    main()
