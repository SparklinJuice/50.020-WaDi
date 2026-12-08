from pathlib import Path
import json
import threading
import tkinter as tk
from tkinter import ttk
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

class UserGUI:
    def __init__(self, root):
        self.root = root
        self.root.title("Anormalies Detection Tool")
        self.root.geometry("1010x690")

        self.root.columnconfigure(0, weight=1)
        self.root.columnconfigure(1, weight=1)
        self.root.rowconfigure(0, weight=1)

        self.alerts_data = []

        main = ttk.Frame(root, padding = 14)
        ttk.Label(main, text="Anormalies Detection Tool", font=("Sans", 16, "bold")).grid(row=0, column=0, columnspan=3, sticky="w", pady=(0, 14))

        self.main_panel()
        self.right_panel()

    # Define placement of UI widgets
    def main_panel(self):
        main_panel = ttk.Frame(self.root, padding=10)
        main_panel.grid(row=0, column=0, sticky="nsew")
        main_panel.columnconfigure(0, weight=1)
        main_panel.rowconfigure(0, weight=0)
        main_panel.rowconfigure(1, weight=1)
        main_panel.rowconfigure(2, weight=2)

        self.top_text = tk.Text(main_panel, height=2, bg="#bfbfbf")
        self.top_text.grid(row=0, column=0, sticky="nsew", pady=(0, 10))
        self.set_readonly_text(self.top_text, "Ready...")

        list_frame = ttk.Frame(main_panel)
        list_frame.grid(row=1, column=0, sticky="nsew", pady=(0,10))
        list_frame.columnconfigure(0, weight=1)
        list_frame.rowconfigure(0, weight=1)

        self.middle_listbox = tk.Listbox(list_frame, exportselection=False)
        self.middle_listbox.grid(row=0, column=0, sticky="nsew")
        self.middle_listbox.bind("<<ListboxSelect>>", self.on_item_select)

        scrollbar = ttk.Scrollbar(list_frame, command=self.middle_listbox.yview)
        scrollbar.grid(row=0, column=1, sticky="ns")
        self.middle_listbox.config(yscrollcommand=scrollbar.set)

        self.bottom_text = tk.Text(main_panel, height=6, state="disabled", bg="#bfbfbf")
        self.bottom_text.grid(row=2, column=0, sticky="nsew")

    def right_panel(self):
        right_panel = ttk.Frame(self.root, padding=10)
        right_panel.grid(row=0, column=1, sticky="nsew")
        right_panel.columnconfigure(0, weight=1)
        right_panel.rowconfigure(0, weight=0)
        right_panel.rowconfigure(1, weight=0)
        right_panel.rowconfigure(2, weight=1)

        btn_frame = ttk.Frame(right_panel)
        btn_frame.grid(row=0, column=0, sticky="nsew", pady=(0,5))
        btn_frame.columnconfigure(0, weight=1)
        btn_frame.columnconfigure(1, weight=1)
        self.run_btn = ttk.Button(btn_frame, text="Run Detector", command=self.run_detector).grid(row=0, column=0)
        self.clear_btn = ttk.Button(btn_frame, text="Clear", command=self.clear_all).grid(row=0, column=1)

        # Graphs
        graph_frame = ttk.Frame(right_panel)
        graph_frame.grid(row=1, column=0, columnspan=2, sticky="nsew")
        graph_frame.columnconfigure(0, weight=1)
        graph_frame.columnconfigure(1, weight=1)
        graph_frame.rowconfigure(1, weight=0)
        graph_frame.rowconfigure(3, weight=0)

        first_label = ttk.Label(graph_frame, text="Isolation Forest", font=("Sans", 12, "bold"))
        first_label.grid(row=0, column=0, columnspan=2, pady=(0,5))
        graph1 = Figure(figsize=(5,1), dpi=100)
        ax1 = graph1.add_subplot(111)
        canvas1 = FigureCanvasTkAgg(graph1, master=graph_frame)
        canvas1.get_tk_widget().grid(row=1, column=0, columnspan=2, pady=(0,10))

        second_label = ttk.Label(graph_frame, text="LSTM-Autoencoder", font=("Sans", 12, "bold"))
        second_label.grid(row=2, column=0, columnspan=2, pady=(0,5))
        graph2 = Figure(figsize=(5,1), dpi=100)
        ax2 = graph2.add_subplot(111)
        canvas2= FigureCanvasTkAgg(graph2, master=graph_frame)
        canvas2.get_tk_widget().grid(row=3, column=0, columnspan=2, pady=(0,10))

        # Chatbot
        chat_frame = ttk.Frame(right_panel)
        chat_frame.grid(row=2, column=0, sticky="nsew")
        chat_frame.columnconfigure(0, weight=1)
        chat_frame.rowconfigure(0, weight=0)
        chat_frame.rowconfigure(1, weight=1)
        chat_frame.rowconfigure(2, weight=0)

        chat_label = ttk.Label(chat_frame, text="Chatbot", font=("Sans", 12, "bold"))
        chat_label.grid(row=0, column=0, pady=(0,5), columnspan=2)

        self.chat_history = tk.Text(chat_frame, height=20, state="disabled", bg="#bfbfbf", font=("Sans", 9))
        self.chat_history.grid(row=1, column=0, columnspan=2, sticky="nsew")
        self.chat_history.tag_configure("user", foreground="#298032")
        self.chat_history.tag_configure("llm", foreground="#6f59e8")

        self.chat_input = ttk.Entry(chat_frame)
        self.chat_input.grid(row=2, column=0, sticky="ew", padx=(0,5))
        self.chat_input.bind("<Return>", self.send_chat_input)

        self.chat_btn = ttk.Button(chat_frame, text="Send", command=self.send_chat_input)
        self.chat_btn.grid(row=2, column=1)

    # --- Helper Functions ---
    def run_detector(self):
        # TODO: Main function, to be filled up
        self.sample_get_alert()
        if (self.alerts_data):
            self.populate_list()

    def clear_all(self):
        self.set_readonly_text(self.top_text, "")
        self.middle_listbox.delete(0, tk.END)
        self.set_readonly_text(self.bottom_text, "")
        self.chat_input.delete(0, tk.END)
        self.set_readonly_text(self.chat_history, "")

    def set_readonly_text(self, text_widget, content):
        text_widget.config(state="normal")
        text_widget.delete("1.0", tk.END)
        text_widget.insert("1.0", content)
        text_widget.config(state="disabled")

    def populate_list(self):
        self.middle_listbox.delete(0, tk.END)
        for alert in self.alerts_data:
            self.middle_listbox.insert(alert["alert_id"], "Alert " + str(alert["alert_id"]) + ": " + str(alert["llm_context"]["duration_s"]))
        self.set_readonly_text(self.top_text, str(len(self.alerts_data)) + " Alerts discovered!")

    def on_item_select(self, event):
        select = self.middle_listbox.curselection()
        if (select):
            self.set_readonly_text(self.bottom_text, self.alerts_data[select[0]]["llm_context"])

    # --- Chatbot ---
    def send_chat_input(self, event=None):
        msg = self.chat_input.get().strip()
        if (not msg):
            return
        self.chat_input.delete(0, tk.END)
        self.update_chat_history("You", msg, tag="user")

        self.chat_btn.config(state="disabled")
        self.chat_input.config(state="disabled")
        threading.Thread(target=self.get_llm_reply, args=(msg,), daemon=True).start()
    
    def update_chat_history(self, sender, msg, tag):
        self.chat_history.config(state="normal")
        self.chat_history.insert(tk.END, f"{sender}: {msg}\n", tag)
        self.chat_history.see(tk.END)
        self.chat_history.config(state="disabled")

    def get_llm_reply(self, prompt):
        # TODO: connect to llm
        reply = "Some reply"
        self.root.after(0, self.handle_llm_reply, reply)

    def handle_llm_reply(self, reply):
        self.update_chat_history("LLM", reply, tag="llm")
        self.chat_btn.config(state="normal")
        self.chat_input.config(state="normal")
        self.chat_input.focus()

    # --- Get data ---
    def sample_get_graph(self):
        # TODO: to be filled up, getting data to display for graph
        return
        
    def sample_get_alert(self):
        ROOT = Path.cwd()
        if not (ROOT / 'artifacts').is_dir():
            ROOT = ROOT.parent
        ARTIFACTS = ROOT / 'artifacts'
        for path in sorted(ARTIFACTS.glob('lstm_*/ui/alerts.json')):
            alerts = json.loads(path.read_text(encoding='utf-8'))
        self.alerts_data = alerts

def main():
    root = tk.Tk()
    UserGUI(root)
    root.mainloop()

if __name__ == "__main__":
    main()
