import sys

def apply_scrolling(file_path):
    with open(file_path, 'r', encoding='utf-8') as f:
        content = f.read()

    # 1. Update MoodTestScreen
    old_test = """        self.canv = tk.Canvas(self, bg=COLORS["bg"], highlightthickness=0)
        self.canv.pack(fill="both", expand=True)
        
        self.raw_bg = None
        self.bind("<Configure>", self.on_resize)
        self.load_background()"""
    
    new_test = """        self.canv = tk.Canvas(self, bg=COLORS["bg"], highlightthickness=0)
        self.sb = tk.Scrollbar(self, orient="vertical", command=self.canv.yview)
        self.canv.configure(yscrollcommand=self.sb.set)
        
        self.sb.pack(side="right", fill="y")
        self.canv.pack(side="left", fill="both", expand=True)
        
        self.raw_bg = None
        self.bind("<Configure>", self.on_resize)
        self.canv.bind_all("<MouseWheel>", lambda e: self.canv.yview_scroll(int(-1*(e.delta/120)), "units"))
        self.load_background()"""

    # We need to be careful with which class we are replacing in
    # MoodTestScreen is at line 988
    # QuickMoodScreen is at line 894
    # AIAssistantScreen is at line 1082 (already has it?)
    
    # Let's do it class by class
    if 'class QuickMoodScreen(tk.Frame):' in content:
        start = content.find('class QuickMoodScreen(tk.Frame):')
        content = content[:start] + content[start:].replace(old_test, new_test, 1)

    if 'class MoodTestScreen(tk.Frame):' in content:
        start = content.find('class MoodTestScreen(tk.Frame):')
        content = content[:start] + content[start:].replace(old_test, new_test, 1)

    # 2. Add scrollregion updates in render_content
    old_win = 'self.canv.create_window(w/2, 50, window=m, anchor="n", width=min(w-100, 1100), tags="content")'
    new_win = 'win_id = self.canv.create_window(w/2, 50, window=m, anchor="n", width=min(w-100, 1100), tags="content")\n        m.bind("<Configure>", lambda e: self.canv.configure(scrollregion=self.canv.bbox("all")))'
    
    content = content.replace(old_win, new_win)

    with open(file_path, 'w', encoding='utf-8') as f:
        f.write(content)

if __name__ == "__main__":
    apply_scrolling(sys.argv[1])
