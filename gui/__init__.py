"""PyQt5 operator GUI for the code-as-policy agent (entry point: run_gui.py).

console.py      GuiConsole: stop flag + prompts answered by the window (same interface as skills.console.Console)
helpers.py      helper functions Claude defines in its code blocks, and their diffs (no Qt)
code_panel.py   Code and Helpers tabs, Python syntax highlighting
worker.py       AgentWorker: the thread that opens the Session and runs Orchestrator.run()
main_window.py  the window: camera | chat + decision buttons + tabs
"""
