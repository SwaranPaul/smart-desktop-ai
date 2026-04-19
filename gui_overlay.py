"""
gui_overlay.py  (v4 — goal input, status indicator, stop button)
=================================================================
Changes from v2
----------------
1. Goal input field at top — users can set what they're trying to do
2. Ollama connection status indicator (green dot / red dot)
3. Stop button to cancel running pipeline
4. Output box expands with window resize (fill="both", expand=True)
5. Version string corrected to v4
6. Action history display in output area
"""

from __future__ import annotations

import logging
import threading
import tkinter as tk
import tkinter.filedialog as filedialog
from typing import Callable, Optional

import customtkinter as ctk

from config import settings

logger = logging.getLogger(__name__)

CFG_GUI = settings.gui
COL = CFG_GUI.colors
FNT = CFG_GUI.fonts

ctk.set_appearance_mode(CFG_GUI.appearance)
ctk.set_default_color_theme(CFG_GUI.color_theme)

# Panel heights
TERMINAL_HEIGHT = 180
MIN_WIDTH = 520
MIN_HEIGHT = 560


class AgentOverlay(ctk.CTk):
    """
    Floating OS Agent overlay window — v4.

    New features
    ------------
    * Goal text entry
    * Ollama status indicator
    * Cancel/Stop button
    * Resizable output area
    """

    def __init__(
        self,
        on_analyze: Callable[[Callable[[str], None]], None],
        on_explain: Callable[[Callable[[str], None]], None],
        on_autotype: Callable[[Callable[[str], None]], None],
        on_chat_autotype: Callable[[Callable[[str], None]], None],
        on_goal_changed: Optional[Callable[[str], None]] = None,
        on_stop: Optional[Callable[[], None]] = None,
    ) -> None:
        super().__init__()

        self._on_analyze = on_analyze
        self._on_explain = on_explain
        self._on_autotype = on_autotype
        self._on_chat_autotype = on_chat_autotype
        self._on_goal_changed = on_goal_changed
        self._on_stop = on_stop
        self._busy = False
        self._cancel_event = threading.Event()
        self._uploaded_image_path: Optional[str] = None

        # Window setup
        self.title("Smart Desktop AI")
        self.geometry(f"{CFG_GUI.width}x{CFG_GUI.height}")
        self.minsize(MIN_WIDTH, MIN_HEIGHT)
        self.resizable(True, True)
        self.attributes("-alpha", CFG_GUI.alpha)
        self.attributes("-topmost", True)
        self.configure(fg_color=COL.bg_primary)
        self.overrideredirect(True)

        self._centre_window()
        self._build_title_bar()
        self._build_goal_bar()
        self._build_chat_autotype_bar()
        self._build_action_buttons()
        self._build_image_indicator()
        self._build_terminal_console()
        self._build_output_box()
        self._build_resize_grip()
        self._wire_edge_resize()

        self._drag_start_x = 0
        self._drag_start_y = 0
        self._rsz_x = self._rsz_y = self._rsz_w = self._rsz_h = 0

        self._append_terminal("> Smart Desktop AI v4 ready. Press Ctrl+Alt+Space.", "dim")

    # ─────────────────────────────────────────────────────────
    #  Visibility controls
    # ─────────────────────────────────────────────────────────

    def show_overlay(self) -> None:
        self._centre_window()
        self.deiconify()
        self.lift()
        self.focus_force()
        self._append_terminal("> Overlay activated.")

    def hide_overlay(self) -> None:
        self.withdraw()

    def hide_for_action(self) -> None:
        self.withdraw()

    def show_after_action(self) -> None:
        self.deiconify()
        self.lift()

    # ─────────────────────────────────────────────────────────
    #  UI construction
    # ─────────────────────────────────────────────────────────

    def _build_title_bar(self) -> None:
        bar = ctk.CTkFrame(self, fg_color=COL.bg_secondary,
                           corner_radius=0, height=40)
        bar.pack(fill="x")
        bar.pack_propagate(False)

        title_lbl = ctk.CTkLabel(
            bar, text="  🤖  Smart Desktop AI v4",
            font=(FNT.ui_family, FNT.size_title, "bold"),
            text_color=COL.text_primary, anchor="w")
        title_lbl.pack(side="left", padx=12)


        hint_lbl = ctk.CTkLabel(
            bar, text="Ctrl+Alt+Space",
            font=(FNT.ui_family, 10),
            text_color=COL.text_dim, anchor="w")
        hint_lbl.pack(side="left", padx=4)

        # Close button
        ctk.CTkButton(
            bar, text="✕", width=32, height=26, corner_radius=6,
            fg_color="#3D1515", hover_color="#7B2222", text_color="#FF6B6B",
            font=(FNT.ui_family, 11, "bold"),
            command=self.hide_overlay,
        ).pack(side="right", padx=(4, 8), pady=7)

        # Minimize button
        ctk.CTkButton(
            bar, text="─", width=32, height=26, corner_radius=6,
            fg_color="#1E2030", hover_color="#2D3050", text_color=COL.text_dim,
            font=(FNT.ui_family, 13, "bold"),
            command=self.hide_overlay,
        ).pack(side="right", padx=2, pady=7)

        ctk.CTkLabel(
            bar, text="⤢ drag",
            font=(FNT.ui_family, 9),
            text_color=COL.text_dim,
        ).pack(side="right", padx=8)

        # Make title bar draggable
        for widget in (bar, title_lbl, hint_lbl):
            widget.bind("<ButtonPress-1>", self._drag_start)
            widget.bind("<B1-Motion>", self._drag_motion)

    def _build_goal_bar(self) -> None:
        """Goal input field — users can describe what they want to accomplish."""
        frame = ctk.CTkFrame(self, fg_color=COL.bg_secondary, corner_radius=0)
        frame.pack(fill="x", pady=(1, 0))

        ctk.CTkLabel(
            frame, text="🎯",
            font=(FNT.ui_family, 12),
            text_color=COL.text_primary,
        ).pack(side="left", padx=(12, 4), pady=6)

        self._goal_entry = ctk.CTkEntry(
            frame,
            placeholder_text="Set a goal (e.g., 'Write a hello world program')",
            font=(FNT.ui_family, FNT.size_body),
            fg_color=COL.terminal_bg,
            text_color=COL.text_primary,
            border_color=COL.accent_1,
            border_width=1,
            corner_radius=6,
            height=32,
        )
        self._goal_entry.pack(side="left", fill="x", expand=True, padx=(0, 8), pady=6)
        self._goal_entry.bind("<Return>", self._on_goal_entry)
        self._goal_entry.bind("<FocusOut>", self._on_goal_entry)

    def _build_chat_autotype_bar(self) -> None:
        """Chat-to-autotype input field — what the model should write."""
        frame = ctk.CTkFrame(self, fg_color=COL.bg_secondary, corner_radius=0)
        frame.pack(fill="x", pady=(1, 0))

        ctk.CTkLabel(
            frame, text="💬",
            font=(FNT.ui_family, 12),
            text_color=COL.text_primary,
        ).pack(side="left", padx=(12, 4), pady=6)

        self._chat_entry = ctk.CTkEntry(
            frame,
            placeholder_text="What should I write? (e.g., 'A function to sort a list')",
            font=(FNT.ui_family, FNT.size_body),
            fg_color=COL.terminal_bg,
            text_color=COL.text_primary,
            border_color=COL.accent_2,
            border_width=1,
            corner_radius=6,
            height=32,
        )
        self._chat_entry.pack(side="left", fill="x", expand=True, padx=(0, 8), pady=6)
        self._chat_entry.bind("<Return>", lambda e: self._handle_chat_autotype())

        self._chat_btn = ctk.CTkButton(
            frame, text="⌨ Chat & Type",
            width=110,
            font=(FNT.ui_family, FNT.size_button, "bold"),
            text_color=COL.btn_text,
            fg_color="#D35400",
            hover_color="#E67E22",
            corner_radius=6, height=32,
            command=self._handle_chat_autotype,
        )
        self._chat_btn.pack(side="right", padx=(0, 8), pady=6)

    def _build_action_buttons(self) -> None:
        frame = ctk.CTkFrame(self, fg_color=COL.bg_secondary, corner_radius=0)
        frame.pack(fill="x", pady=(1, 0))

        for label, color, cmd in [
            ("🔍  Analyze", COL.btn_analyze, self._handle_analyze),
            ("💡  Explain", COL.btn_explain, self._handle_explain),
            ("⌨  Auto-Type", "#9B59B6", self._handle_autotype),
        ]:
            ctk.CTkButton(
                frame, text=label,
                font=(FNT.ui_family, FNT.size_button, "bold"),
                text_color=COL.btn_text,
                fg_color=color,
                hover_color=self._lighten_hex(color, 0.25),
                corner_radius=8, height=38,
                command=cmd,
            ).pack(side="left", expand=True, fill="x", padx=6, pady=8)

        # Upload Image button
        ctk.CTkButton(
            frame, text="\U0001f5bc Upload",
            font=(FNT.ui_family, FNT.size_button, "bold"),
            text_color=COL.btn_text,
            fg_color="#2980B9",
            hover_color="#3498DB",
            corner_radius=8, height=38,
            command=self._handle_upload_image,
        ).pack(side="left", expand=True, fill="x", padx=6, pady=8)




        # Divider line
        ctk.CTkFrame(self, height=2, fg_color=COL.accent_1,
                     corner_radius=0).pack(fill="x")

    def _build_image_indicator(self) -> None:
        """Indicator bar showing the currently loaded image, hidden by default."""
        self._img_indicator_frame = ctk.CTkFrame(
            self, fg_color="#1A3045", corner_radius=0, height=32,
        )
        # Initially hidden — only packed when an image is loaded

        self._img_indicator_label = ctk.CTkLabel(
            self._img_indicator_frame,
            text="",
            font=(FNT.ui_family, FNT.size_body),
            text_color="#5DADE2",
            anchor="w",
        )
        self._img_indicator_label.pack(side="left", padx=(12, 4), pady=4)

        ctk.CTkButton(
            self._img_indicator_frame,
            text="\u2715",
            width=26, height=22, corner_radius=4,
            fg_color="#3D1515", hover_color="#7B2222",
            text_color="#FF6B6B",
            font=(FNT.ui_family, 11, "bold"),
            command=self._clear_uploaded_image,
        ).pack(side="right", padx=(4, 8), pady=4)

    def _build_terminal_console(self) -> None:
        """Hacker-style neon-green terminal — FIXED height, never expands."""
        ctk.CTkLabel(
            self, text="  ◈  Pipeline Output",
            font=(FNT.ui_family, 10, "bold"),
            text_color=COL.accent_2, anchor="w",
        ).pack(fill="x", padx=12, pady=(8, 2))

        outer = ctk.CTkFrame(self, fg_color=COL.accent_1,
                             corner_radius=8, height=TERMINAL_HEIGHT)
        outer.pack(fill="x", padx=10, pady=(0, 4))
        outer.pack_propagate(False)

        self._terminal = tk.Text(
            outer,
            background=COL.terminal_bg,
            foreground=COL.terminal_text,
            font=(FNT.terminal_family, FNT.size_terminal),
            relief="flat", borderwidth=0, wrap="word",
            state="disabled", cursor="arrow",
            highlightthickness=1,
            highlightbackground=COL.accent_1,
        )

        sb = tk.Scrollbar(outer, command=self._terminal.yview,
                          bg=COL.bg_secondary, troughcolor=COL.terminal_bg,
                          relief="flat", borderwidth=0, width=8)
        self._terminal.configure(yscrollcommand=sb.set)
        sb.pack(side="right", fill="y")
        self._terminal.pack(fill="both", expand=True, padx=2, pady=2)

        self._terminal.tag_configure("normal", foreground=COL.terminal_text)
        self._terminal.tag_configure("dim", foreground=COL.terminal_dim)
        self._terminal.tag_configure("error", foreground=COL.terminal_err)
        self._terminal.tag_configure(
            "bold", foreground="#FFFFFF",
            font=(FNT.terminal_family, FNT.size_terminal, "bold"))

    def _build_output_box(self) -> None:
        """Output panel — EXPANDS with window resize (fill=both, expand=True)."""
        ctk.CTkLabel(
            self, text="  ◈  AI Output",
            font=(FNT.ui_family, 10, "bold"),
            text_color=COL.accent_2, anchor="w",
        ).pack(fill="x", padx=12, pady=(4, 2))

        outer = ctk.CTkFrame(self, fg_color=COL.accent_2, corner_radius=8)
        outer.pack(fill="both", expand=True, padx=10, pady=(0, 8))

        self._output_box = tk.Text(
            outer,
            background=COL.output_bg,
            foreground=COL.output_text,
            font=(FNT.ui_family, FNT.size_body),
            relief="flat", borderwidth=0, wrap="word",
            state="disabled", cursor="arrow",
            padx=8, pady=6,
            highlightthickness=0,
        )

        sb2 = tk.Scrollbar(outer, command=self._output_box.yview,
                           bg="#DDDDEE", troughcolor=COL.output_bg,
                           relief="flat", borderwidth=0, width=8)
        self._output_box.configure(yscrollcommand=sb2.set)
        sb2.pack(side="right", fill="y")
        self._output_box.pack(fill="both", expand=True, padx=2, pady=2)

    def _build_resize_grip(self) -> None:
        grip = tk.Label(
            self, text="⤢",
            bg=COL.bg_primary, fg=COL.text_dim,
            cursor="size_nw_se",
            font=(FNT.ui_family, 12),
        )
        grip.place(relx=1.0, rely=1.0, anchor="se", x=-4, y=-4)
        grip.bind("<ButtonPress-1>", self._resize_start)
        grip.bind("<B1-Motion>", self._resize_motion)

    def _wire_edge_resize(self) -> None:
        for strip_cfg in [
            dict(relx=1.0, rely=0.0, anchor="ne",
                 width=6, relheight=1.0, cursor="size_we"),
            dict(relx=0.0, rely=1.0, anchor="sw",
                 relwidth=1.0, height=6, cursor="size_ns"),
        ]:
            cursor = strip_cfg.pop("cursor")
            strip = tk.Frame(self, bg=COL.bg_primary, cursor=cursor)
            strip.place(**strip_cfg)
            strip.bind("<ButtonPress-1>", self._resize_start)
            strip.bind("<B1-Motion>",
                       lambda e, c=cursor: self._resize_motion_edge(e, c))

    # ─────────────────────────────────────────────────────────
    #  Public API
    # ─────────────────────────────────────────────────────────

    def update_status(self, connected: bool) -> None:
        """No-op — status dot removed."""
        pass

    def get_goal(self) -> str:
        """Get the current goal text."""
        return self._goal_entry.get().strip()

    def get_chat_prompt(self) -> str:
        """Get the current chat-to-autotype prompt text."""
        return self._chat_entry.get().strip()

    def is_busy(self) -> bool:
        return self._busy

    def get_cancel_event(self) -> threading.Event:
        return self._cancel_event

    # ─────────────────────────────────────────────────────────
    #  Button handlers
    # ─────────────────────────────────────────────────────────

    def _on_goal_entry(self, event=None) -> None:
        goal = self._goal_entry.get().strip()
        if self._on_goal_changed:
            self._on_goal_changed(goal)

    def _handle_analyze(self) -> None:
        self._run_in_thread("Analyze Screen", self._on_analyze)

    def _handle_explain(self) -> None:
        self._run_in_thread("Explain", self._on_explain)


    def _handle_autotype(self) -> None:
        self._run_in_thread("Auto-Type", self._on_autotype)

    def _handle_chat_autotype(self) -> None:
        self._run_in_thread("Chat-to-Autotype", self._on_chat_autotype)

    def _handle_stop(self) -> None:
        if self._busy:
            self._cancel_event.set()
            self._append_terminal("> ⬛ Stop requested — cancelling...", "error")

    def _handle_upload_image(self) -> None:
        """Open a file dialog to select an image for analysis."""
        filetypes = [
            ("Image files", "*.png *.jpg *.jpeg *.bmp *.webp *.tiff"),
            ("All files", "*.*"),
        ]
        path = filedialog.askopenfilename(
            title="Select an image to analyze",
            filetypes=filetypes,
            parent=self,
        )
        if path:
            self._uploaded_image_path = path
            fname = path.rsplit("/", 1)[-1].rsplit("\\", 1)[-1]
            self._img_indicator_label.configure(text=f"\U0001f4ce  {fname}")
            self._img_indicator_frame.pack(fill="x")
            self._append_terminal(f"> \U0001f5bc Image loaded: {fname}", "bold")

    def _clear_uploaded_image(self) -> None:
        """Remove the uploaded image and revert to screen-capture mode."""
        self._uploaded_image_path = None
        self._img_indicator_frame.pack_forget()
        self._append_terminal("> \U0001f5bc Image cleared — back to screen capture mode.", "dim")

    def _run_in_thread(
        self,
        label: str,
        handler: Callable[[Callable[[str], None]], None],
    ) -> None:
        if self._busy:
            self._append_terminal("> Already processing — please wait.", "error")
            return

        self._busy = True
        self._cancel_event.clear()
        self._clear_terminal()
        self._clear_output()
        self._append_terminal(f"> [{label}] initiated...", "bold")

        def _worker() -> None:
            try:
                handler(self._queue_terminal_update)
            except Exception as exc:
                self._queue_terminal_update(f"ERROR: {exc}")
                logger.error("Worker exception", exc_info=True)
            finally:
                self.after(0, self._mark_idle)

        threading.Thread(
            target=_worker, name=f"Worker-{label}", daemon=True
        ).start()

    def _mark_idle(self) -> None:
        self._busy = False
        self._cancel_event.clear()
        self._append_terminal("> Pipeline complete.", "dim")

    # ─────────────────────────────────────────────────────────
    #  Thread-safe widget updaters
    # ─────────────────────────────────────────────────────────

    def _queue_terminal_update(self, message: str) -> None:
        lm = message.lower()
        if "error" in lm or "fail" in lm:
            tag = "error"
        elif "complete" in lm or "ready" in lm or "validated" in lm or "succeeded" in lm:
            tag = "bold"
        elif "flushed" in lm or "vram" in lm:
            tag = "dim"
        else:
            tag = "normal"
        self.after(0, lambda m=message, t=tag: self._append_terminal(m, t))

    def set_output(self, text: str) -> None:
        self.after(0, lambda t=text: self._replace_output(t))

    # ─────────────────────────────────────────────────────────
    #  Direct widget writes — GUI thread only
    # ─────────────────────────────────────────────────────────

    def _append_terminal(self, msg: str, tag: str = "normal") -> None:
        self._terminal.configure(state="normal")
        self._terminal.insert("end", msg + "\n", tag)
        self._terminal.see("end")
        self._terminal.configure(state="disabled")

    def _clear_terminal(self) -> None:
        self._terminal.configure(state="normal")
        self._terminal.delete("1.0", "end")
        self._terminal.configure(state="disabled")

    def _replace_output(self, text: str) -> None:
        self._output_box.configure(state="normal")
        self._output_box.delete("1.0", "end")
        self._output_box.insert("1.0", text)
        self._output_box.see("1.0")
        self._output_box.configure(state="disabled")

    def _clear_output(self) -> None:
        self._replace_output("")

    def get_output_text(self) -> str:
        return self._output_box.get("1.0", "end-1c")

    # ─────────────────────────────────────────────────────────
    #  Dialogs
    # ─────────────────────────────────────────────────────────

    def ask_string(self, title: str, prompt: str) -> Optional[str]:
        """Show a thread-safe input dialog."""
        import queue
        result_q = queue.Queue()

        def _do_ask():
            dialog = ctk.CTkInputDialog(text=prompt, title=title)
            val = dialog.get_input()
            result_q.put(val)

        self.after(0, _do_ask)
        return result_q.get()

    def ask_yes_no(self, title: str, message: str) -> bool:
        """Show a thread-safe yes/no dialog via message box."""
        import tkinter.messagebox as messagebox
        import queue
        result_q = queue.Queue()

        def _do_ask():
            val = messagebox.askyesno(title, message, parent=self)
            result_q.put(val)

        self.after(0, _do_ask)
        return result_q.get()

    # ─────────────────────────────────────────────────────────
    #  Drag to move
    # ─────────────────────────────────────────────────────────

    def _drag_start(self, event) -> None:
        self._drag_start_x = event.x
        self._drag_start_y = event.y

    def _drag_motion(self, event) -> None:
        x = self.winfo_x() + (event.x - self._drag_start_x)
        y = self.winfo_y() + (event.y - self._drag_start_y)
        self.geometry(f"+{x}+{y}")

    # ─────────────────────────────────────────────────────────
    #  Resize
    # ─────────────────────────────────────────────────────────

    def _resize_start(self, event) -> None:
        self._rsz_x = event.x_root
        self._rsz_y = event.y_root
        self._rsz_w = self.winfo_width()
        self._rsz_h = self.winfo_height()

    def _resize_motion(self, event) -> None:
        dx = event.x_root - self._rsz_x
        dy = event.y_root - self._rsz_y
        self.geometry(
            f"{max(MIN_WIDTH, self._rsz_w + dx)}x"
            f"{max(MIN_HEIGHT, self._rsz_h + dy)}"
        )

    def _resize_motion_edge(self, event, cursor: str) -> None:
        dx = event.x_root - self._rsz_x
        dy = event.y_root - self._rsz_y
        nw = max(MIN_WIDTH, self._rsz_w + dx) if "we" in cursor else self._rsz_w
        nh = max(MIN_HEIGHT, self._rsz_h + dy) if "ns" in cursor else self._rsz_h
        self.geometry(f"{nw}x{nh}")

    # ─────────────────────────────────────────────────────────
    #  Utilities
    # ─────────────────────────────────────────────────────────

    def _centre_window(self) -> None:
        sw, sh = self.winfo_screenwidth(), self.winfo_screenheight()
        self.geometry(
            f"{CFG_GUI.width}x{CFG_GUI.height}"
            f"+{(sw - CFG_GUI.width) // 2}+{(sh - CFG_GUI.height) // 2}"
        )

    @staticmethod
    def _lighten_hex(hex_color: str, factor: float) -> str:
        h = hex_color.lstrip("#")
        r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
        return (
            f"#{min(255, int(r + (255 - r) * factor)):02X}"
            f"{min(255, int(g + (255 - g) * factor)):02X}"
            f"{min(255, int(b + (255 - b) * factor)):02X}"
        )