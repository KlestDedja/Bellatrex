"""NiceGUI page composition for the interactive Bellatrex explorer."""

from __future__ import annotations

import asyncio
import base64
import socket
import threading

from nicegui import app, ui
from nicegui.events import GenericEventArguments

from .models import InteractPlot
from .rendering import build_plotly_figure, print_tree_rule, render_tree_image

_TRANSPARENT_PIXEL = "data:image/gif;base64,R0lGODlhAQABAAD/ACwAAAAAAQABAAACADs="
_NO_CLIENT_TIMEOUT = 60.0  # seconds to wait for a first browser tab


def extract_click_selection(args: object) -> tuple[str | None, str]:
    """Read the small event payload emitted by the Plotly click handler."""
    if not isinstance(args, dict):
        return None, "Select a tree point to inspect it"

    tree_name = args.get("tree_name")
    if not isinstance(tree_name, str) or not tree_name.isdecimal():
        tree_name = None

    text = str(args.get("text") or "Select a tree point to inspect it")
    return tree_name, text


def _image_data_url(image_png: bytes) -> str:
    return "data:image/png;base64," + base64.b64encode(image_png).decode("ascii")


def build_explorer_page(
    plots: list[InteractPlot],
    render_context: dict | None = None,
    *,
    tree_renderer=render_tree_image,
    rule_printer=print_tree_rule,
) -> None:
    """Compose the explorer page; kept separate from ``ui.run`` for easy tests."""
    tree_cache: dict[str, tuple[str, str]] = {}
    tree_names = {point.name for plot in plots for point in plot.points}

    with (
        ui.dialog().props("maximized") as tree_dialog,
        ui.card().style("width:100vw; height:100vh; max-width:none; padding:1rem;"),
    ):
        with ui.row().style("width:100%; align-items:center; justify-content:space-between;"):
            tree_title = (
                ui.label("Selected tree")
                .classes("text-xl font-semibold")
                .style("flex:1; min-width:0;")
                .mark("tree-title")
            )
            ui.button(icon="close", on_click=tree_dialog.close).props("flat round").mark(
                "close-tree"
            )
        tree_subtitle = (
            ui.label().classes("text-sm text-gray-500").style("width:100%;").mark("tree-subtitle")
        )
        with ui.scroll_area().style(
            "width:100%; height:calc(100vh - 7rem); border:1px solid #e5e7eb; "
            "border-radius:0.25rem; background:#f3f4f6;"
        ):
            tree_image = (
                ui.element("img")
                .props(f'src={_TRANSPARENT_PIXEL} alt="Selected tree diagram"')
                .style("max-width:none; background:white;")
                .mark("tree-image")
            )
            tree_image.set_visibility(False)

    sample_index = render_context.get("sample_index", "unknown") if render_context else "unknown"
    page = ui.column().style("width:100%; gap:0;")
    with page:
        ui.label(f"Bellatrex visual explanation, sample {sample_index}").classes(
            "text-2xl font-bold p-4"
        ).style("width:100%;").mark("explorer-title")
        info_label = (
            ui.label("Click a point to inspect the corresponding tree")
            .classes("text-sm italic text-gray-500 px-4 pb-2")
            .style("width:100%;")
            .mark("explorer-status")
        )

    def open_tree(tree_name: str, subtitle: str) -> None:
        if render_context is None:
            ui.notify("Tree rendering context is unavailable.", color="warning")
            return

        try:
            rule_printer(tree_name, render_context)
            if tree_name not in tree_cache:
                tree_png, title = tree_renderer(tree_name, render_context)
                tree_cache[tree_name] = (_image_data_url(tree_png), title)
            image_source, title = tree_cache[tree_name]
        except (KeyError, IndexError, OSError, TypeError, ValueError) as exc:
            ui.notify(f"Could not render tree {tree_name}: {exc}", color="negative")
            return

        tree_title.set_text(title)
        tree_subtitle.set_text(subtitle)
        tree_image.props(f"src={image_source}")
        tree_image.set_visibility(True)
        info_label.set_text(f"Opened {title}")
        tree_dialog.open()

    def on_plotly_click(event: GenericEventArguments) -> None:
        tree_name, text = extract_click_selection(event.args)
        info_label.set_text(text)
        if tree_name in tree_names:
            open_tree(tree_name, text)

    with page:
        with ui.row().classes("w-full flex-wrap items-start justify-center gap-4 px-2"):
            for index, interactplot in enumerate(plots):
                plot_element = (
                    ui.plotly(build_plotly_figure(interactplot))
                    .classes("max-w-full")
                    .mark(f"explorer-plot-{index}")
                )
                plot_element.on(
                    "plotly_click",
                    on_plotly_click,
                    js_handler=(
                        "(event) => {"
                        " const point = event?.points?.[0] || {};"
                        " emit({tree_name: point.customdata, text: point.text});"
                        "}"
                    ),
                )


def run_explorer(
    plots: list[InteractPlot],
    render_context: dict | None = None,
    *,
    port: int | None = None,
    show: bool = True,
) -> None:
    """Run until the last explorer tab closes, or the user presses Ctrl+C."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        pass
    else:
        raise RuntimeError(
            "The Bellatrex explorer must be started from a standalone Python script, "
            "not from Jupyter or another running event loop."
        )
    connected_clients: set[str] = set()

    def create_page():
        client = ui.context.client

        def stop_if_last_tab_closed():
            if client.id not in connected_clients:
                return
            connected_clients.remove(client.id)
            if not connected_clients:
                app.shutdown()

        # Wait for reconnections so a page refresh does not stop the server.
        client.on_connect(lambda: connected_clients.add(client.id))
        client.on_delete(stop_if_last_tab_closed)
        build_explorer_page(plots, render_context)

    def stop_if_nobody_connected():
        if not connected_clients:
            print(
                f"Bellatrex explorer: no browser connected in {_NO_CLIENT_TIMEOUT:g} s, stopping."
            )
            app.shutdown()

    if port is None:
        with socket.socket() as free_socket:
            free_socket.bind(("127.0.0.1", 0))
            port = free_socket.getsockname()[1]
    # ui.run adds middleware; Starlette refuses that once an earlier explorer has run.
    app.middleware_stack = None
    app.user_middleware.clear()
    # A thread timer, cancelled below: app.timer/on_startup would live on in later runs.
    no_client_timer = threading.Timer(_NO_CLIENT_TIMEOUT, stop_if_nobody_connected)
    no_client_timer.start()
    try:
        ui.run(
            create_page,
            title="Bellatrex",
            host="127.0.0.1",
            port=port,
            show=show,
            native=False,
            reload=False,
        )
    except KeyboardInterrupt:
        pass  # let the calling script continue
    finally:
        no_client_timer.cancel()
