import tkinter as tk
from tkinter import ttk, messagebox
import pickle
import pandas as pd
import sys
import json
from pathlib import Path
import os
import webbrowser
from urllib.parse import quote_plus
from PIL import Image, ImageTk, ImageEnhance

# --- Themes Configuration ---
DARK_COLORS = {
    "bg": "#000000",
    "card": "#0a0a0a",
    "card_border": "#1f1f1f",
    "primary": "#ff3b3b",        # Neon Red
    "primary_glow": "#ff0000",
    "secondary": "#3b82f6",      # Sci-fi Blue
    "accent": "#ff3b3b",
    "accent_pink": "#800000",
    "accent_orange": "#92400e",
    "success": "#22c55e",
    "text": "#ffffff",
    "text_dim": "#a3a3a3",
    "sidebar": "#000000",
    "input_bg": "#0a0a0a"
}

LIGHT_COLORS = {
    "bg": "#f8fafc", "card": "#ffffff", "card_border": "#e2e8f0",
    "primary": "#7c3aed", "primary_glow": "#8b5cf6", "secondary": "#db2777",
    "accent": "#0891b2", "accent_pink": "#be123c", "accent_orange": "#d97706",
    "success": "#059669", "text": "#0f172a",
    "text_dim": "#64748b", "sidebar": "#f1f5f9", "input_bg": "#f1f5f9"
}

COLORS = DARK_COLORS # Default

APP_SETTINGS = {"store_history": True, "rec_count": 5, "theme": "dark"}

def load_settings():
    global APP_SETTINGS, COLORS
    try:
        settings_path = Path(__file__).resolve().parent / "data" / "settings.json"
        if settings_path.exists():
            with open(settings_path, "r", encoding="utf-8") as f:
                APP_SETTINGS.update(json.load(f))
            if APP_SETTINGS.get("theme") == "light":
                COLORS = LIGHT_COLORS
            else:
                COLORS = DARK_COLORS
    except Exception as e:
        print(f"Error loading settings: {e}")

def save_settings():
    try:
        settings_path = Path(__file__).resolve().parent / "data" / "settings.json"
        settings_path.parent.mkdir(parents=True, exist_ok=True)
        with open(settings_path, "w", encoding="utf-8") as f:
            json.dump(APP_SETTINGS, f, indent=4)
    except Exception as e:
        print(f"Error saving settings: {e}")

# Load settings initially
load_settings()

FONTS = {
    "h1": ("Rockwell", 52, "bold"), # Authentic Slab Serif Western Header
    "h2": ("Rockwell", 28, "bold"),
    "h3": ("Rockwell", 18, "bold"),
    "body": ("Georgia", 12),        # Classic Serif for body
    "button": ("Rockwell", 14, "bold"),
    "icon": ("Segoe UI Emoji", 14)
}

# --- Paths ---
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)

DATASET_PATH = DATA_DIR / "game_dataset.csv"
USERS_PATH = DATA_DIR / "users.json"
HISTORY_PATH = DATA_DIR / "history.json"

LOGIN_IMAGE_PATH = BASE_DIR / "assets" / "login_visual.png"
LANDING_BG_PATH = BASE_DIR / "assets" / "landing_bg.png"
INTRO_BG_PATH = BASE_DIR / "assets" / "intro_bg.png"
LOGIN_BG_PATH = BASE_DIR / "assets" / "login_bg.jpg"
SEARCHRESULT_BG_PATH = BASE_DIR / "assets" / "searchresult_bg.jpg"
DASHBOARD_BG_PATH = BASE_DIR / "assets" / "dashboard_bg.png"
LOGO_PATH = BASE_DIR / "assets" / "logo.png"
QUICK_SCAN_BG_PATH = BASE_DIR / "assets" / "quick_scan_bg.png"
MOOD_TEST_BG_PATH = BASE_DIR / "assets" / "cod.png"
AI_CHAT_BG_PATH = BASE_DIR / "assets" / "spiderman.png"
RESULTS_BG_PATH = BASE_DIR / "assets" / "results_bg.png"

# --- Global Data ---
GAMES_DATA = pd.DataFrame()
ML_MODEL = None
CHAT_MODEL = None
VECTORIZER = None

MOOD_METADATA = {
    "Happy": {"icon": "😊", "color": "#10b981"},
    "Excited": {"icon": "🤩", "color": "#f59e0b"},
    "Relaxed": {"icon": "😌", "color": "#06b6d4"},
    "Bored": {"icon": "😐", "color": "#a855f7"},
    "Sad": {"icon": "😢", "color": "#3b82f6"},
    "Angry": {"icon": "😠", "color": "#ef4444"},
    "Stressed": {"icon": "😰", "color": "#ec4899"},
    "Focused": {"icon": "🧠", "color": "#6366f1"},
    "Unknown": {"icon": "❓", "color": "#999"}
}

# --- Global Data (Accessible to all classes) ---
# (Already defined above)

def initialize_data():
    global GAMES_DATA, ML_MODEL, CHAT_MODEL, VECTORIZER
    print(f"Initializing data from {BASE_DIR}...")
    
    missing_assets = []

    try:
        if DATASET_PATH.exists():
            GAMES_DATA = pd.read_csv(DATASET_PATH)
            print(f"Loaded {len(GAMES_DATA)} games.")
        else:
            messagebox.showerror("Critical Error", f"Neural game database missing!\nPath: {DATASET_PATH}")
            print(f"Critical: {DATASET_PATH} not found.")
            missing_assets.append("game_dataset.csv")
    except Exception as e:
        messagebox.showerror("Initialization Error", f"Failed to load games database: {e}\nPath: {DATASET_PATH}")
        print(f"Error loading games: {e}")

    try:
        p1 = BASE_DIR / "data" / "model.pkl"
        if p1.exists():
            ML_MODEL = pickle.load(open(p1, "rb"))
            print("Main model loaded.")
        else:
            missing_assets.append("model.pkl")
    except Exception as e:
        print(f"Error loading model.pkl: {e}")

    try:
        p2 = BASE_DIR / "data" / "chat_model.pkl"
        p3 = BASE_DIR / "data" / "vectorizer.pkl"
        if p2.exists() and p3.exists():
            CHAT_MODEL = pickle.load(open(p2, "rb"))
            VECTORIZER = pickle.load(open(p3, "rb"))
            print("Chat models loaded.")
        else:
            if not p2.exists(): missing_assets.append("chat_model.pkl")
            if not p3.exists(): missing_assets.append("vectorizer.pkl")
    except Exception as e:
        print(f"Error loading chat models: {e}")

    if missing_assets:
        msg = "The following neural assets are missing. Some features may be disabled:\n\n" + "\n".join(f"• {a}" for a in missing_assets)
        messagebox.showwarning("Neural Link Warning", msg)
        
    # Ensure at least one admin user exists
    users = load_users()
    if not users:
        print("Initializing default administrator account...")
        default_admin = {
            "id": 1,
            "name": "Administrator",
            "email": "admin@gmail.com",
            "password": "admin",
            "role": "admin",
            "status": "active"
        }
        save_users([default_admin])

def load_users():
    if not USERS_PATH.exists(): return []
    try: return json.loads(USERS_PATH.read_text(encoding="utf-8"))
    except: return []

def save_users(users): USERS_PATH.write_text(json.dumps(users, indent=2), encoding="utf-8")

def load_history():
    if not HISTORY_PATH.exists(): return []
    try: return json.loads(HISTORY_PATH.read_text(encoding="utf-8"))
    except: return []

def save_history(history):
    HISTORY_PATH.write_text(json.dumps(history, indent=4), encoding="utf-8")

def record_history(email, test_type, mood, details="", games=None):
    if not APP_SETTINGS.get("store_history", True):
        return
    import datetime
    history = load_history()
    entry = {
        "email": email,
        "type": test_type,
        "mood": mood,
        "details": details,
        "games": games or [],
        "timestamp": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    }
    history.append(entry)
    save_history(history)

def build_link(g):
    for k in ("Game_Link", "Game_URL", "Link", "URL"):
        if isinstance(g.get(k), str) and g[k].strip(): return g[k].strip()
    name = g.get('Game_Name','')
    return f"https://store.steampowered.com/search/?term={quote_plus(name)}"

def prepare_shaped_logo(path, size, radius=40, circular=False):
    """Load and shape the logo with professional rounded or circular corners."""
    try:
        from PIL import ImageDraw
        img = Image.open(path).convert("RGBA").resize(size, Image.Resampling.LANCZOS)
        
        # Create mask
        mask = Image.new("L", size, 0)
        draw = ImageDraw.Draw(mask)
        if circular:
            draw.ellipse((0, 0, size[0], size[1]), fill=255)
        else:
            draw.rounded_rectangle((0, 0, size[0], size[1]), radius=radius, fill=255)
        
        # Apply mask
        output = Image.new("RGBA", size, (0, 0, 0, 0))
        output.paste(img, (0, 0), mask=mask)
        return ImageTk.PhotoImage(output)
    except Exception as e:
        print(f"Logo shaping error: {e}")
        return None

# --- Widgets ---

class CustomSlider(tk.Canvas):
    def __init__(self, parent, var, low_text, high_text, color1="#3b82f6", color2="#ef4444", width=420):
        super().__init__(parent, width=width, height=90, bg="#0a0a0a", highlightthickness=0)
        self.var = var; self.width = width; self.pad = 30
        self.color1 = color1; self.color2 = color2
        self.low_text = low_text; self.high_text = high_text
        
        self.bind("<Button-1>", self.on_click)
        self.bind("<B1-Motion>", self.on_click)
        self.draw()

    def draw(self):
        self.delete("all")
        v = self.var.get()
        # Track (simulated gradient with steps)
        steps = 30
        h = 5
        y = 45
        draw_w = self.width - 2 * self.pad
        for i in range(steps):
            x1 = self.pad + (i / steps) * draw_w
            x2 = self.pad + ((i + 1) / steps) * draw_w
            # Linear interpolation of color
            r1, g1, b1 = self.hex_to_rgb(self.color1)
            r2, g2, b2 = self.hex_to_rgb(self.color2)
            r = int(r1 + (r2 - r1) * (i / steps))
            g = int(g1 + (g2 - g1) * (i / steps))
            b = int(b1 + (b2 - b1) * (i / steps))
            self.create_rectangle(x1, y-h/2, x2, y+h/2, fill=f'#{r:02x}{g:02x}{b:02x}', outline="")

        # Knob Position
        knob_x = self.pad + ((v - 1) / 2) * draw_w
        # Knob
        self.create_oval(knob_x-12, y-12, knob_x+12, y+12, fill="white", outline="")
        # Value Badge
        self.create_oval(knob_x-14, y-42, knob_x+14, y-14, fill="#1f2937", outline="#ff3b3b")
        self.create_text(knob_x, y-28, text=str(v), fill="white", font=("Segoe UI", 10, "bold"))

        # Labels
        self.create_text(self.pad, y+30, text=self.low_text, fill="#555", font=("Segoe UI", 9), anchor="nw")
        self.create_text(self.width-self.pad, y+30, text=self.high_text, fill="#555", font=("Segoe UI", 9), anchor="ne")

    def on_click(self, e):
        draw_w = self.width - 2 * self.pad
        val = 1 + ((e.x - self.pad) / draw_w) * 2
        val = max(1, min(3, round(val)))
        self.var.set(val)
        self.draw()

    def hex_to_rgb(self, h):
        h = h.lstrip('#')
        return tuple(int(h[i:i+2], 16) for i in (0, 2, 4))

class ChoiceSelector(tk.Frame):
    def __init__(self, parent, var, options, color="#3b82f6"):
        super().__init__(parent, bg="#080808")
        self.var = var
        self.options = options
        self.color = color
        self.buttons = []
        
        container = tk.Frame(self, bg="")
        # Note: bg="" might not work, let's use parent bg or forced dark
        self.configure(bg="#000000", highlightthickness=0)
        container.configure(bg="#000000")
        container.pack(expand=True, fill="both")
        
        for text, icon, val in options:
            btn = self.create_choice_btn(container, text, icon, val)
            btn.pack(side="left", padx=8, expand=True, fill="both")
            self.buttons.append((btn, val))
        
        self.update_selection()

    def create_choice_btn(self, parent, text, icon, val):
        btn_f = tk.Frame(parent, bg="#000000", padx=10, pady=10, highlightthickness=0, cursor="hand2")
        
        icon_lbl = tk.Label(btn_f, text=icon, font=("Segoe UI Emoji", 32), bg="#000000", fg="#444")
        icon_lbl.pack()
        
        text_lbl = tk.Label(btn_f, text=text.upper(), font=("Segoe UI", 9, "bold"), bg="#000000", fg="#444")
        text_lbl.pack(pady=(5, 0))
        
        def on_click(e):
            self.var.set(val)
            self.update_selection()

        def on_enter(e, f=btn_f):
            if self.var.get() != val:
                for child in f.winfo_children(): child.configure(fg="#888")

        def on_leave(e, f=btn_f):
            if self.var.get() != val:
                for child in f.winfo_children(): child.configure(fg="#444")
            
        for w in [btn_f, icon_lbl, text_lbl]:
            w.bind("<Button-1>", on_click)
            w.bind("<Enter>", on_enter)
            w.bind("<Leave>", on_leave)
            
        return btn_f

    def update_selection(self):
        current_val = self.var.get()
        for btn_f, val in self.buttons:
            is_selected = (val == current_val)
            fg_col = "#cc0000" if is_selected else "#444"
            
            btn_f.configure(bg="#000000")
            for child in btn_f.winfo_children():
                child.configure(bg="#000000", fg=fg_col)

class PremiumButton(tk.Canvas):
    def __init__(self, parent, text, command, width=200, height=50, color="#cc0000", text_color="white"):
        super().__init__(parent, width=width, height=height, bg=parent["bg"], highlightthickness=0, cursor="hand2")
        self.command = command; self.color = color
        if color == "#222":
            self.hover_color = "#444"
        elif color == "#b91c1c":
            self.hover_color = "#ef4444"
        elif color == "#e2e8f0":
            self.hover_color = "#cbd5e1"
        else:
            self.hover_color = "#ff4d4d"
        self.rect = self.create_round_rect(0, 0, width, height, 15, color)
        self.txt = self.create_text(width/2, height/2, text=text, fill=text_color, font=("Impact", 16))
        self.bind("<Enter>", self.on_enter); self.bind("<Leave>", self.on_leave); self.bind("<Button-1>", self.on_click)
    def create_round_rect(self, x, y, w, h, r, col):
        pts = [x+r, y, x+w-r, y, x+w, y, x+w, y+r, x+w, y+h-r, x+w, y+h, x+w-r, y+h, x+r, y+h, x, y+h, x, y+h-r, x, y+r, x, y]
        return self.create_polygon(pts, fill=col, smooth=True)
    def on_enter(self, e): self.itemconfig(self.rect, fill=self.hover_color)
    def on_leave(self, e): self.itemconfig(self.rect, fill=self.color)
    def on_click(self, e): (self.command() if self.command else None)

class PremiumEntry(tk.Frame):
    def __init__(self, parent, label_text, show=None, initial=""):
        super().__init__(parent, bg="#000000") # Base background
        header_f = tk.Frame(self, bg="#000000")
        header_f.pack(fill="x")
        tk.Label(header_f, text=label_text.upper(), fg=COLORS["primary"], bg="#000000", font=("Segoe UI", 9, "bold")).pack(side="left", pady=(5, 5))
        
        self.show = show
        if show == "*":
            self.toggle_btn = tk.Button(header_f, text="👁", bg="#000000", fg=COLORS["text_dim"], relief="flat", font=("Segoe UI", 10),
                                        command=self.toggle_visibility, activebackground="#000000", activeforeground=COLORS["primary"], cursor="hand2")
            self.toggle_btn.pack(side="right")
            
        self.f = tk.Frame(self, bg="#222", padx=1, pady=1) # Minimalist border for input only
        self.f.pack(fill="x")
        self.entry = tk.Entry(self.f, show=show, bg="#000", fg=COLORS["text"], insertbackground=COLORS["text"], relief="flat", font=FONTS["body"], borderwidth=8)
        self.entry.pack(fill="x")
        if initial: self.entry.insert(0, initial)
        
    def toggle_visibility(self):
        if self.entry.cget("show") == "*":
            self.entry.config(show="")
            self.toggle_btn.config(fg=COLORS["primary"])
        else:
            self.entry.config(show="*")
            self.toggle_btn.config(fg=COLORS["text_dim"])
            
    def get(self): return self.entry.get()

class CollectionCard(tk.Frame):
    def __init__(self, parent, title, price, image_path=None):
        super().__init__(parent, bg=COLORS["bg"], padx=10, pady=10)
        
        # Outer glow frame
        self.outer = tk.Frame(self, bg=COLORS["card_border"], padx=1, pady=1)
        self.outer.pack(fill="both", expand=True)
        
        self.inner = tk.Frame(self.outer, bg=COLORS["card"], padx=20, pady=20)
        self.inner.pack(fill="both", expand=True)
        
        # Image Placeholder (Circle)
        self.canvas = tk.Canvas(self.inner, width=120, height=120, bg=COLORS["card"], highlightthickness=0)
        self.canvas.pack(pady=(0, 15))
        self.canvas.create_oval(5, 5, 115, 115, outline=COLORS["accent_pink"], width=2, fill=COLORS["bg"])
        self.canvas.create_text(60, 60, text="🎮", font=("Segoe UI Emoji", 32), fill=COLORS["text"])
        
        tk.Label(self.inner, text=title, fg=COLORS["text"], bg=COLORS["card"], font=("Segoe UI", 14, "bold")).pack()
        tk.Label(self.inner, text=f"Price: ${price}", fg=COLORS["text_dim"], bg=COLORS["card"], font=("Segoe UI", 10)).pack(pady=(5, 0))
        
        # Hover effect
        self.inner.bind("<Enter>", lambda e: self.outer.configure(bg=COLORS["accent_pink"]))
        self.inner.bind("<Leave>", lambda e: self.outer.configure(bg=COLORS["card_border"]))

# --- App Engine ---

class MoodGridApp(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("MoodOutlaw | Neural System")
        self.geometry("1200x750")
        initialize_data()
        self.current_user = None
        self.current_frame_name = "IntroScreen"
        self.container = tk.Frame(self, bg=COLORS["bg"])
        self.container.pack(fill="both", expand=True)
        self.container.grid_rowconfigure(0, weight=1); self.container.grid_columnconfigure(0, weight=1)
        self.show_frame("IntroScreen")

    def show_frame(self, name, **kwargs):
        # Access Control: Require login for protected screens
        protected = ["HomeScreen", "ProfileScreen", "SettingsScreen", "AdminDashboard", "AdminHistoryScreen",
                     "QuickMoodScreen", "MoodTestScreen", "AIAssistantScreen", "ResultScreen", "HistoryScreen", "EditProfileScreen"]
        
        if name in protected and not self.current_user:
            messagebox.showinfo("Login Required", "Please login to access this section.")
            name = "LoginScreen"
            
        self.current_frame_name = name
        frame_class = globals()[name]
        f = frame_class(parent=self.container, controller=self, **kwargs)
        f.grid(row=0, column=0, sticky="nsew")
        f.tkraise()
        self.current_frame = f  # Store reference to current frame
        
    def switch_theme(self, mode):
        global COLORS
        COLORS = LIGHT_COLORS if mode == "light" else DARK_COLORS
        self.configure(bg=COLORS["bg"])
        self.container.configure(bg=COLORS["bg"])
        self.show_frame(self.current_frame_name)

class LoadingScreen(tk.Frame):
    """Gaming-style cinematic loading screen with sequential message animation"""
    def __init__(self, parent, controller):
        super().__init__(parent, bg="#000000")
        self.controller = controller
        self.canv = tk.Canvas(self, bg="#000000", highlightthickness=0)
        self.canv.pack(fill="both", expand=True)
        
        self.bind("<Configure>", self.on_resize)
        self.progress_index = 0
        self.max_frames = 40  # 6 seconds at 150ms per frame (40 * 150ms = 6000ms)
        self.raw_bg = None
        self.bg_photo = None
        self.on_complete_callback = None  # Callback when animation completes
        self.load_background()
        self.after(100, self.render_loading)
        self.after(100, self.animate)
    
    def set_on_complete(self, callback):
        """Set callback function to execute when loading completes"""
        self.on_complete_callback = callback
    
    def load_background(self):
        """Load gaming-themed background image for loading screen"""
        try:
            from pathlib import Path
            # Load loading background image
            loading_path = Path(__file__).parent / "assets" / "loading.bg.jpg"
            if loading_path.exists():
                self.raw_bg = Image.open(loading_path)
            else:
                # Fallback to gaming_bg if loading image not found
                fallback_path = Path(__file__).parent / "assets" / "gaming_bg.png"
                if fallback_path.exists():
                    self.raw_bg = Image.open(fallback_path)
        except:
            self.raw_bg = None
    
    def update_bg(self, w, h):
        """Update gaming-themed background image to fit canvas with optimal darkening"""
        if self.raw_bg and w > 100 and h > 100:
            try:
                img = self.raw_bg.resize((w, h), Image.Resampling.LANCZOS)
                # Darken for text visibility while keeping gaming aesthetic
                img = ImageEnhance.Brightness(img).enhance(0.25)
                # Add slight contrast for dramatic effect
                img = ImageEnhance.Contrast(img).enhance(1.2)
                self.bg_photo = ImageTk.PhotoImage(img)
                self.canv.create_image(0, 0, image=self.bg_photo, anchor="nw", tags="bg")
            except:
                pass
    
    def on_resize(self, e):
        self.render_loading()
    
    def render_loading(self):
        self.canv.delete("all")
        w, h = self.winfo_width(), self.winfo_height()
        if w < 100: w = 1366
        if h < 100: h = 768
        
        # Load background
        self.update_bg(w, h)
        
        # Calculate smooth progress (0.0 to 1.0)
        smooth_progress = min(self.progress_index / self.max_frames, 1.0)
        
        # Fade in effect for main title
        title_alpha = min(self.progress_index / 5, 1.0)
        title_color = self._interpolate_color("#1a1a1a", "#ffffff", title_alpha)
        self.canv.create_text(w/2, h/2 - 120, text="⚙ NEURAL SYSTEM", font=("Impact", 56), fill=title_color, tags="content")
        
        subtitle_alpha = min(max(self.progress_index - 3, 0) / 5, 1.0)
        subtitle_color = self._interpolate_color("#330000", "#ff3b3b", subtitle_alpha)
        self.canv.create_text(w/2, h/2 - 50, text="INITIALIZING", font=("Impact", 56), fill=subtitle_color, tags="content")
        
        # Sequential messages - only one visible at a time
        messages = [
            "🔄 Loading user input values...",
            "📊 Processing data & analyzing...",
            "🧠 Training neural model...",
            "🎮 Recommending games for you..."
        ]
        
        frame_per_msg = self.max_frames // len(messages)  # 10 frames per message (~1.5 sec)
        current_msg_index = int(self.progress_index / frame_per_msg)
        current_msg_index = min(current_msg_index, len(messages) - 1)
        
        # Get current message in phase
        msg_frame_in_phase = self.progress_index % frame_per_msg
        
        # Fade in: first 3 frames
        fade_in_frames = 3
        # Stable: middle frames
        stable_frames = frame_per_msg - 6
        # Fade out: last 3 frames
        fade_out_frames = 3
        
        if msg_frame_in_phase < fade_in_frames:
            # Fade in with slide up effect
            msg_alpha = msg_frame_in_phase / fade_in_frames
            offset_y = 20 * (1 - msg_alpha)
        elif msg_frame_in_phase < fade_in_frames + stable_frames:
            # Stable display
            msg_alpha = 1.0
            offset_y = 0
        else:
            # Fade out with slide down effect
            fade_progress = (msg_frame_in_phase - fade_in_frames - stable_frames) / fade_out_frames
            msg_alpha = 1.0 - fade_progress
            offset_y = 20 * fade_progress
        
        # Display only current message with animation
        current_msg = messages[current_msg_index]
        msg_color = self._interpolate_color("#330000", "#ff3b3b", msg_alpha)
        
        # Draw message with animation effect
        self.canv.create_text(w/2, h/2 + 40 + offset_y, text=current_msg, 
                             font=("Segoe UI", 16, "bold"), fill=msg_color, tags="content")
        
        # Draw checkmarks for completed messages
        completed_y = h/2 - 40
        for i in range(current_msg_index):
            self.canv.create_text(w/2 - 180 + (i * 50), completed_y, text="✓", 
                                 font=("Segoe UI", 18, "bold"), fill="#10b981", tags="content")
        
        # Pulse effect for current message indicator
        pulse = abs((self.progress_index % 20) - 10) / 10.0 * 0.3 + 0.7
        pulse_color = self._interpolate_color("#ff3b3b", "#ffff00", pulse * 0.5)
        self.canv.create_oval(w/2 - 200, h/2 + 35 + offset_y, w/2 - 180, h/2 + 55 + offset_y,
                             fill=pulse_color, outline="", tags="content")
        
        # Loading bar
        bar_w = 450
        bar_h = 16
        bar_x = w/2 - bar_w/2
        bar_y = h/2 + 140
        
        # Outer glow with pulse
        glow_pulse = abs((self.progress_index % 15) - 7.5) / 7.5 * 0.2 + 0.8
        glow_color1 = self._interpolate_color("#1a0000", "#ff6b6b", smooth_progress * glow_pulse)
        self.canv.create_rectangle(bar_x - 8, bar_y - 8, bar_x + bar_w + 8, bar_y + bar_h + 8, 
                                  fill=glow_color1, outline="", tags="content")
        
        # Mid glow
        glow_color2 = self._interpolate_color("#330000", "#ff3b3b", smooth_progress * 0.6)
        self.canv.create_rectangle(bar_x - 4, bar_y - 4, bar_x + bar_w + 4, bar_y + bar_h + 4, 
                                  fill=glow_color2, outline="", tags="content")
        
        # Background bar
        self.canv.create_rectangle(bar_x, bar_y, bar_x + bar_w, bar_y + bar_h, 
                                  fill="#0a0a0a", outline="#ff3b3b", width=2, tags="content")
        
        # Fill progress with gradient effect
        fill_w = smooth_progress * bar_w
        self.canv.create_rectangle(bar_x, bar_y, bar_x + fill_w, bar_y + bar_h, 
                                  fill="#ff3b3b", outline="", tags="content")
        
        # Highlight
        highlight_h = bar_h / 3
        self.canv.create_rectangle(bar_x, bar_y, bar_x + fill_w, bar_y + highlight_h, 
                                  fill="#ff6b6b", outline="", tags="content")
        
        # Moving shine effect
        shine_pos = bar_x + smooth_progress * bar_w - 5
        if shine_pos > bar_x:
            self.canv.create_oval(shine_pos - 8, bar_y - 2, shine_pos + 8, bar_y + bar_h + 2, 
                                 fill="#ffffff", outline="", tags="content")
        
        # Percentage with glow
        percent = int(smooth_progress * 100)
        self.canv.create_text(w/2, bar_y + 50, text=f"{percent}%", font=("Segoe UI", 14, "bold"), 
                             fill="#ff3b3b", tags="content")
        
        # Animated dots
        dot_y = bar_y + 100
        dot_count = int((smooth_progress * 3) % 3) + 1
        dots = "●" * dot_count + "○" * (3 - dot_count)
        self.canv.create_text(w/2, dot_y, text=dots, font=("Segoe UI", 20), fill="#ff3b3b", tags="content")
    
    def _interpolate_color(self, color1, color2, alpha):
        """Smooth color interpolation for fade effects"""
        # Convert named colors to hex
        color_map = {'white': '#ffffff', 'black': '#000000', 'red': '#ff0000'}
        c1_hex = color_map.get(color1, color1)
        c2_hex = color_map.get(color2, color2)
        
        c1 = tuple(int(c1_hex[i:i+2], 16) for i in (1, 3, 5))
        c2 = tuple(int(c2_hex[i:i+2], 16) for i in (1, 3, 5))
        c = tuple(min(255, int(c1[i] + (c2[i] - c1[i]) * alpha)) for i in range(3))
        return f"#{c[0]:02x}{c[1]:02x}{c[2]:02x}"
    
    def animate(self):
        if self.progress_index < self.max_frames:
            self.progress_index += 1
            self.render_loading()
            self.after(150, self.animate)  # 150ms per frame
        else:
            # Animation complete - trigger callback if set
            if self.on_complete_callback:
                self.on_complete_callback()

# --- Shared UI ---

class Sidebar(tk.Frame):
    def __init__(self, parent, controller):
        super().__init__(parent, bg="#0a0a0a", width=100)
        self.pack_propagate(False)
        self.pack(side="left", fill="y")
        
        self.controller = controller
        
        # Logo at top (Clickable)
        self.logo = prepare_shaped_logo(LOGO_PATH, (70, 70), circular=True)
        if self.logo:
            self.logo_btn = tk.Button(self, image=self.logo, bg="#0a0a0a", relief="flat", 
                                     activebackground="#0a0a0a", cursor="hand2",
                                     command=lambda: controller.show_frame("HomeScreen"))
            self.logo_btn.pack(pady=20)
        
        # EXPLORE FEATURES Section
        divider = tk.Frame(self, bg="#1f1f1f", height=2)
        divider.pack(fill="x", pady=10)
        
        # Label
        tk.Label(self, text="EXPLORE", fg="#ff3b3b", bg="#0a0a0a", font=("Impact", 10, "bold")).pack()
        tk.Label(self, text="FEATURES", fg="#ff3b3b", bg="#0a0a0a", font=("Impact", 10, "bold")).pack()
        
        # Icons bar with features
        features = [
            ("⌂", "Home", "HomeScreen"),
            ("📊", "Mood Test", "MoodTestScreen"),
            ("🎮", "Quick Scan", "QuickMoodScreen"),
            ("💬", "AI Chat", "AIAssistantScreen"),
            ("📜", "History", "HistoryScreen"),
            ("👤", "Profile", "ProfileScreen"),
            ("⚙", "Settings", "SettingsScreen"),
        ]
        
        # Add Admin Dashboard if user is admin
        if controller.current_user and controller.current_user.get("role") == "admin":
            features.insert(4, ("📈", "Admin", "AdminDashboard"))
        
        icons_frame = tk.Frame(self, bg="#0a0a0a")
        icons_frame.pack(pady=15, fill="x")
        
        for icon, label, screen in features:
            btn_frame = tk.Frame(icons_frame, bg="#0a0a0a")
            btn_frame.pack(pady=6, padx=5)
            
            is_active = (screen == controller.current_frame_name)
            fg_color = "#ff3b3b" if is_active else "#666"
            
            btn = tk.Button(btn_frame, text=icon, font=("Segoe UI Symbol", 18), 
                           bg="#0a0a0a", fg=fg_color, relief="flat",
                           activebackground="#0a0a0a", activeforeground="#ff3b3b",
                           cursor="hand2",
                           command=lambda s=screen: self._navigate(s))
            btn.pack()
            
            name_lbl = tk.Label(btn_frame, text=label, fg=fg_color, bg="#0a0a0a", font=("Segoe UI", 7, "bold"))
            name_lbl.pack()
            
            # Hover effect
            def on_enter(e, b=btn, l=name_lbl):
                b.config(fg="#ff3b3b")
                l.config(fg="#ff3b3b")
            def on_leave(e, b=btn, l=name_lbl, active=is_active):
                color = "#ff3b3b" if active else "#666"
                b.config(fg=color)
                l.config(fg=color)
            
            btn.bind("<Enter>", on_enter)
            btn.bind("<Leave>", on_leave)
            name_lbl.bind("<Enter>", on_enter)
            name_lbl.bind("<Leave>", on_leave)
        
        # Spacer
        tk.Label(self, bg="#0a0a0a").pack(expand=True)
        
        # Logout at bottom
        logout_frame = tk.Frame(self, bg="#0a0a0a")
        logout_frame.pack(pady=20)
        
        logout_btn = tk.Button(logout_frame, text="🚪", font=("Segoe UI Symbol", 16), 
                              bg="#0a0a0a", fg="#404040", relief="flat",
                              activebackground="#0a0a0a", activeforeground="#ff3b3b",
                              cursor="hand2",
                              command=lambda: controller.show_frame("LoginScreen"))
        logout_btn.pack()
        
        logout_lbl = tk.Label(logout_frame, text="Logout", fg="#404040", bg="#0a0a0a", font=("Segoe UI", 7, "bold"))
        logout_lbl.pack()
        
        def on_logout_enter(e):
            logout_btn.config(fg="#ff3b3b")
            logout_lbl.config(fg="#ff3b3b")
        def on_logout_leave(e):
            logout_btn.config(fg="#404040")
            logout_lbl.config(fg="#404040")
        
        logout_btn.bind("<Enter>", on_logout_enter)
        logout_btn.bind("<Leave>", on_logout_leave)
        logout_lbl.bind("<Enter>", on_logout_enter)
        logout_lbl.bind("<Leave>", on_logout_leave)
    
    def _navigate(self, screen_name):
        self.controller.show_frame(screen_name)


# --- Screens ---
class IntroScreen(tk.Frame):
    def __init__(self, parent, controller):
        super().__init__(parent, bg="black")
        self.controller = controller
        self.canv = tk.Canvas(self, bg="black", highlightthickness=0)
        self.canv.pack(fill="both", expand=True)
        
        self.raw_bg = None
        self.bind("<Configure>", self.on_resize)
        # Robust Binding: Bind directly to the canvas widget instead of individual items
        self.canv.bind("<Button-1>", self.on_canvas_click)
        self.load_background()

    def on_canvas_click(self, event):
        # Identify the item at the click coordinates
        item = self.canv.find_closest(event.x, event.y)
        tags = self.canv.gettags(item)
        if "title_btn" in tags:
            try:
                self.controller.show_frame("LandingScreen")
            except Exception as e:
                messagebox.showerror("Neural Error", f"Navigation Failed: {e}")

    def load_background(self):
        try:
            if INTRO_BG_PATH.exists():
                self.raw_bg = Image.open(INTRO_BG_PATH)
                self.update_bg()
            else: self.render_content()
        except: self.render_content()

    def update_bg(self):
        w, h = self.winfo_width(), self.winfo_height()
        if w > 1 and h > 1:
            self.canv.delete("bg")
            if self.raw_bg:
                iw, ih = self.raw_bg.size
                ratio = max(w/iw, h/ih)
                nw, nh = int(iw * ratio), int(ih * ratio)
                img = self.raw_bg.resize((nw, nh), Image.Resampling.LANCZOS)
                img = ImageEnhance.Brightness(img).enhance(0.85)
                self.bg_photo = ImageTk.PhotoImage(img)
                self.canv.create_image(w/2, h/2, image=self.bg_photo, anchor="center", tags="bg")
            self.render_content()

    def on_resize(self, e): self.update_bg()

    def render_content(self):
        self.canv.delete("content")
        w, h = self.winfo_width(), self.winfo_height()
        if w < 10: return

        # --- Top Header (Institutional Identity) ---
        # Positioned between the logos
        self.canv.create_text(w/2, 45, text="GAYATRI VIDYA PARISHAD", 
                               font=("Rockwell", 26, "bold"), fill="white", tags="content")
        self.canv.create_text(w/2, 85, text="COLLEGE FOR DEGREE AND PG COURSES(A)", 
                               font=("Rockwell", 18, "bold"), fill="white", tags="content")
        self.canv.create_text(w/2, 120, text="Department of Computer Applications", 
                               font=("Georgia", 14, "italic"), fill="#ccc", tags="content")

        # --- Side Logos (High Quality Overlays) ---
        # Left Logo
        l_logo_path = BASE_DIR / "assets" / "college_logo.png"
        if l_logo_path.exists():
            self.l_logo_img = prepare_shaped_logo(l_logo_path, (120, 120), circular=True)
            if self.l_logo_img: self.canv.create_image(w/2 - 400, 85, image=self.l_logo_img, tags="content")

        # Right Logo
        r_logo_path = BASE_DIR / "assets" / "dept_logo.png"
        if r_logo_path.exists():
            self.r_logo_img = prepare_shaped_logo(r_logo_path, (120, 120), circular=False, radius=10)
            if self.r_logo_img: self.canv.create_image(w/2 + 400, 85, image=self.r_logo_img, tags="content")

        # --- HUD Elements (Gaming Visual Effects) ---
        self.canv.create_line(30, 200, 30, 150, 80, 150, fill="#ff3b3b", width=2, tags="content") # TL
        self.canv.create_line(w-30, 200, w-30, 150, w-80, 150, fill="#ff3b3b", width=2, tags="content") # TR
        self.canv.create_line(30, h-120, 30, h-70, 80, h-70, fill="#ff3b3b", width=2, tags="content") # BL
        self.canv.create_line(w-30, h-120, w-30, h-70, w-80, h-70, fill="#ff3b3b", width=2, tags="content") # BR

        # --- High-Visibility RDR2 Style Title (Moved UP) ---
        title_text = "SMART MOOD BASED\nGAME RECOMMENDATION"
        title_y = 230 
        
        # Tactical Hover Frame (Hidden by default)
        # (Removed bright hover frame)


        # NEON GLOW EFFECT (Layered for Neatness)
        self.shadow_id = self.canv.create_text(w/2+3, title_y + 3, text=title_text, font=("Rockwell", 40, "bold"), 
                               fill="#000", justify="center", tags="content title_btn")
        self.glow_id = self.canv.create_text(w/2+1, title_y + 1, text=title_text, font=("Rockwell", 40, "bold"), 
                               fill="#ff3b3b", justify="center", tags="content title_btn")
        
        self.main_title_id = self.canv.create_text(w/2, title_y, text=title_text, font=("Rockwell", 40, "bold"), 
                               fill="white", justify="center", tags="content title_btn")
        
        # Subtitle enhancement
        subtitle = "AI-BASED SYSTEM TO RECOMMEND GAMES BASED ON USER MOOD & BEHAVIOR"
        self.subtitle_id = self.canv.create_text(w/2, title_y + 80, text=subtitle, 
                               font=("Segoe UI", 11, "bold"), fill="#ff3b3b", tags="content title_btn")

        # Interaction Instruction
        self.canv.create_text(w/2, title_y + 120, text="[ CLICK TITLE TO INITIALIZE NEURAL SYSTEM ]", 
                               font=("Courier", 12, "bold"), fill="white", tags="content title_btn")

        # Footer Info (HIGH VISIBILITY POSITIONING)
        # Left Side: Project Guide
        self.canv.create_text(60, h-200, text="Project Guide:", 
                               font=("Rockwell", 14, "bold"), fill="#ff3b3b", anchor="sw", tags="content")
        self.canv.create_text(60, h-170, text="Prof. I.S. Pallavi", 
                               font=("Rockwell", 20, "bold"), fill="white", anchor="sw", tags="content")
        self.canv.create_text(60, h-145, text="Director of MCA", 
                               font=("Rockwell", 13), fill="white", anchor="sw", tags="content")
        # Left Separator Line with Glow Effect
        self.canv.create_line(60, h-135, 300, h-135, fill="#ff3b3b", width=3, tags="content")
        self.canv.create_line(60, h-135, 300, h-135, fill="#ff7070", width=1, tags="content") # Inner bright core
        
        # Right Side: Presented By
        self.canv.create_text(w-60, h-260, text="Presented By:", 
                               font=("Rockwell", 14, "bold"), fill="#ff3b3b", anchor="se", justify="right", tags="content")
        self.canv.create_text(w-60, h-230, text="E. Kiran", 
                               font=("Rockwell", 20, "bold"), fill="white", anchor="se", justify="right", tags="content")
        self.canv.create_text(w-60, h-205, text="PG242502017", 
                               font=("Rockwell", 13), fill="white", anchor="se", justify="right", tags="content")
        self.canv.create_text(w-60, h-180, text="MCA (2025-2026)", 
                               font=("Rockwell", 13), fill="white", anchor="se", justify="right", tags="content")
        self.canv.create_text(w-60, h-155, text="SEM-IV", 
                               font=("Rockwell", 13), fill="white", anchor="se", justify="right", tags="content")
        # Right Separator Line with Glow Effect
        self.canv.create_line(w-300, h-145, w-60, h-145, fill="#ff3b3b", width=3, tags="content")
        self.canv.create_line(w-300, h-145, w-60, h-145, fill="#ff7070", width=1, tags="content") # Inner bright core

        # --- High-Visibility Exit Icon & Bar (SAFE ZONE - TOP RIGHT) ---
        # Positioned clearly below the logos where it won't be cut off
        exit_x, exit_y = w - 180, h - 60
        
        # Exit Icon & Text
        exit_id = self.canv.create_text(exit_x, exit_y, text="🚪 EXIT SYSTEM", font=("Rockwell", 12, "bold"), 
                                         fill="#ff3b3b", justify="center", tags="content")
        
        def on_exit_click(e): self.controller.destroy()
        def on_exit_enter(e):
            self.canv.itemconfig(exit_id, fill="white")
            self.canv.config(cursor="hand2")
        def on_exit_leave(e):
            self.canv.itemconfig(exit_id, fill="#ff3b3b")
            self.canv.config(cursor="")

        for item in [exit_id]:
            self.canv.tag_bind(item, "<Button-1>", on_exit_click)
            self.canv.tag_bind(item, "<Enter>", on_exit_enter)
            self.canv.tag_bind(item, "<Leave>", on_exit_leave)

        # Cool Hover Effects
        def on_enter(e):
            self.canv.itemconfig(self.main_title_id, fill="#ff3b3b", font=("Rockwell", 42, "bold"))
            self.canv.itemconfig(self.glow_id, fill="white", font=("Rockwell", 42, "bold"))
            self.canv.itemconfig(self.shadow_id, font=("Rockwell", 42, "bold"))
            self.canv.config(cursor="hand2")

        def on_leave(e):
            self.canv.itemconfig(self.main_title_id, fill="white", font=("Rockwell", 40, "bold"))
            self.canv.itemconfig(self.glow_id, fill="#ff3b3b", font=("Rockwell", 40, "bold"))
            self.canv.itemconfig(self.shadow_id, font=("Rockwell", 40, "bold"))
            self.canv.config(cursor="")

        self.canv.tag_bind("title_btn", "<Enter>", on_enter)
        self.canv.tag_bind("title_btn", "<Leave>", on_leave)

class LandingScreen(tk.Frame):
    def __init__(self, parent, controller):
        super().__init__(parent, bg=COLORS["bg"])
        self.controller = controller
        self.canvas = tk.Canvas(self, bg=COLORS["bg"], highlightthickness=0)
        self.canvas.pack(fill="both", expand=True)
        self.bind("<Configure>", self.on_resize)
        self.load_background()

    def load_background(self):
        try:
            if LANDING_BG_PATH.exists():
                self.raw_bg = Image.open(LANDING_BG_PATH)
                self.update_bg()
            else:
                self.canvas.configure(bg="#020617")
                self.render_content() # Render content anyway if no bg
        except: pass

    def update_bg(self):
        w, h = self.winfo_width(), self.winfo_height()
        if w > 1 and h > 1:
            if self.raw_bg:
                img = self.raw_bg.resize((w, h), Image.Resampling.LANCZOS)
                # Darken the background for better text contrast
                img = ImageEnhance.Brightness(img).enhance(0.4)
                self.bg_photo = ImageTk.PhotoImage(img)
                self.canvas.create_image(0, 0, image=self.bg_photo, anchor="nw")
            self.render_content()

    def on_resize(self, e):
        self.update_bg()

    def render_content(self):
        self.canvas.delete("overlay")
        w, h = self.winfo_width(), self.winfo_height()
        
        # --- Back Arrow (To Intro) ---
        back_id = self.canvas.create_text(40, 40, text="←", fill=COLORS["text"], font=("Segoe UI", 32, "bold"), tags="overlay")
        self.canvas.tag_bind(back_id, "<Button-1>", lambda e: self.controller.show_frame("IntroScreen"))
        self.canvas.tag_bind(back_id, "<Enter>", lambda e: [self.canvas.itemconfig(back_id, fill=COLORS["primary"]), self.canvas.config(cursor="hand2")])
        self.canvas.tag_bind(back_id, "<Leave>", lambda e: [self.canvas.itemconfig(back_id, fill=COLORS["text"]), self.canvas.config(cursor="")])

        # --- Top Bar ---
        # Logo Image (MOOD OUTLAW) with Professional Glow
        self.logo_img = prepare_shaped_logo(LOGO_PATH, (150, 150), circular=True)
        if self.logo_img:
            self.canvas.create_oval(58, 58, 212, 212, outline=COLORS["primary"], width=5, tags="overlay")
            self.canvas.create_image(60, 60, image=self.logo_img, anchor="nw", tags="overlay")
        else:
            self.canvas.create_text(60, 60, text="GAME HUB", fill=COLORS["primary"], font=("Rockwell", 42, "bold"), anchor="nw", tags="overlay")
        
        # Nav Links
        items = [
            ("ABOUT", lambda: self.controller.show_frame("AboutScreen")),
            ("LOGIN/SIGNUP", lambda: self.controller.show_frame("LoginScreen")),
            ("ADMIN", lambda: self.controller.show_frame("LoginScreen", admin_mode=True))
        ]
        
        for i, (text, cmd) in enumerate(items):
            x = w - 450 + (i * 160)
            btn_id = self.canvas.create_text(x, 75, text=text, fill=COLORS["text"], font=("Segoe UI", 12, "bold"), tags="overlay")
            self.canvas.tag_bind(btn_id, "<Button-1>", lambda e, c=cmd: c())
            self.canvas.tag_bind(btn_id, "<Enter>", lambda e, id=btn_id: self.canvas.itemconfig(id, fill=COLORS["primary"]))
            self.canvas.tag_bind(btn_id, "<Leave>", lambda e, id=btn_id: self.canvas.itemconfig(id, fill=COLORS["text"]))

        # --- Hero Section ---
        self.canvas.create_text(w/2, h/2 - 120, text="DEAD OR ALIVE", fill=COLORS["text"], font=("Rockwell", 48, "bold"), tags="overlay")
        self.canvas.create_text(w/2, h/2 - 40, text="GAMING", fill=COLORS["primary"], font=("Rockwell", 82, "bold"), tags="overlay")
        
        desc = "Find the perfect game for your current mood.\nDiscover new worlds based on how you feel."
        self.canvas.create_text(w/2, h/2 + 60, text=desc, fill=COLORS["text_dim"], font=("Segoe UI", 14), justify="center", tags="overlay")
        
        # --- Suggested Games Section ---
        self.canvas.create_text(w/2, h/2 + 120, text="SUGGESTED FOR ALL MOODS", fill=COLORS["text_dim"], font=("Segoe UI", 14, "bold"), tags="overlay")
        
        demo_games = [
            ("gow.png",      "GOD OF WAR",        "God of War"),
            ("rdr2.png",     "RDR 2",             "Red Dead Redemption 2"),
            ("ac.png",       "ASSASSIN'S CREED",  "Assassin's Creed"),
            ("spiderman.png","SPIDER-MAN 2",      "Marvel's Spider-Man 2"),
            ("cod.png",      "CALL OF DUTY",      "Call of Duty"),
            ("tlou2.png",    "THE LAST OF US 2",  "The Last of Us Part II")
        ]
        
        self.demo_photos = [] # Keep references
        num_games = len(demo_games)
        total_width = num_games * 180
        start_x = w/2 - (total_width/2) + 90
        
        for i, (img_name, title, steam_name) in enumerate(demo_games):
            x = start_x + (i * 180)
            y = h/2 + 250
            
            # Card Background
            rect = self.canvas.create_rectangle(x-85, y-100, x+85, y+100, fill=COLORS["card"], outline=COLORS["card_border"], tags="overlay")
            
            # Game Image
            img_path = BASE_DIR / "assets" / img_name
            img_item = None
            if img_path.exists():
                try:
                    img = Image.open(img_path).resize((150, 140), Image.Resampling.LANCZOS)
                    photo = ImageTk.PhotoImage(img)
                    self.demo_photos.append(photo)
                    img_item = self.canvas.create_image(x, y-15, image=photo, tags="overlay")
                except:
                    img_item = self.canvas.create_text(x, y-15, text="🎮", font=("Segoe UI Emoji", 32), fill=COLORS["accent_pink"], tags="overlay")
            else:
                img_item = self.canvas.create_text(x, y-15, text="🎮", font=("Segoe UI Emoji", 32), fill=COLORS["accent_pink"], tags="overlay")
            
            # Title
            txt = self.canvas.create_text(x, y + 80, text=title, fill=COLORS["text"], font=("Segoe UI", 8, "bold"), tags="overlay")
            
            # Bindings — open Steam store page in browser only (no in-app navigation)
            def on_game_click(e, s=steam_name):
                steam_url = f"https://store.steampowered.com/search/?term={quote_plus(s)}"
                webbrowser.open(steam_url)

            def on_card_enter(e, r=rect):
                self.canvas.itemconfig(r, outline=COLORS["accent_pink"])
                self.canvas.config(cursor="hand2")

            def on_card_leave(e, r=rect):
                self.canvas.itemconfig(r, outline=COLORS["card_border"])
                self.canvas.config(cursor="")

            for item in (rect, img_item, txt):
                if item is not None:
                    self.canvas.tag_bind(item, "<Button-1>", on_game_click)
                    self.canvas.tag_bind(item, "<Enter>", on_card_enter)
                    self.canvas.tag_bind(item, "<Leave>", on_card_leave)

        # --- Gaming Consoles (Bottom) ---
        consoles = [("🎮", "PS5"), ("🕹️", "XBOX"), ("💻", "PC"), ("📱", "MOBILE")]
        for i, (icon, name) in enumerate(consoles):
            x = w/2 - 260 + (i * 175)
            self.canvas.create_text(x, h - 50, text=f"{icon} {name}", fill=COLORS["text_dim"], font=("Segoe UI", 10, "bold"), tags="overlay")

class LoginScreen(tk.Frame):
    def __init__(self, parent, controller, admin_mode=False):
        super().__init__(parent, bg=COLORS["bg"])
        self.controller, self.admin_mode = controller, admin_mode
        
        self.canvas = tk.Canvas(self, bg=COLORS["bg"], highlightthickness=0)
        self.canvas.pack(fill="both", expand=True)
        
        self.raw_bg = None
        self.bind("<Configure>", self.on_resize)
        self.load_background()

    def load_background(self):
        try:
            bg_path = SEARCHRESULT_BG_PATH if SEARCHRESULT_BG_PATH.exists() else LOGIN_BG_PATH
            if bg_path.exists():
                self.raw_bg = Image.open(bg_path)
                self.update_bg()
            else:
                self.render_form_overlay()
        except: self.render_form_overlay()

    def update_bg(self):
        w, h = self.winfo_width(), self.winfo_height()
        if w > 1 and h > 1:
            if self.raw_bg:
                img = self.raw_bg.resize((w, h), Image.Resampling.LANCZOS)
                img = ImageEnhance.Brightness(img).enhance(0.45) # Slightly lighter for searchresult_bg
                self.bg_photo = ImageTk.PhotoImage(img)
                self.canvas.create_image(0, 0, image=self.bg_photo, anchor="nw")
            self.render_form_overlay()

    def on_resize(self, e): self.update_bg()

    def render_form_overlay(self):
        self.canvas.delete("form")
        self.render_form()

    def render_form(self):
        w, h = self.winfo_width(), self.winfo_height()
        if w < 10: return
        
        # Destroy existing widgets to prevent duplicates/memory leak
        for attr in ('e', 'p', 'login_btn'):
            if hasattr(self, attr):
                widget = getattr(self, attr)
                if widget:
                    try: widget.destroy()
                    except: pass
                setattr(self, attr, None)

        # Logo & Brand
        self.logo_photo = prepare_shaped_logo(LOGO_PATH, (120, 120), radius=30)
        if self.logo_photo:
            self.canvas.create_image(w/2, h/2 - 200, image=self.logo_photo, tags="form")
        else:
            self.canvas.create_text(w/2, h/2 - 200, text="⚡", font=("Segoe UI Emoji", 32), fill=COLORS["primary"], tags="form")
        
        mode_text = "ADMIN LOGIN" if self.admin_mode else "USER LOGIN"
        self.canvas.create_text(w/2, h/2 - 120, text=mode_text, fill=COLORS["primary"], font=("Segoe UI", 14, "bold"), tags="form")
        
        # Inputs (True Floating Labels & Inputs)
        input_w = 320
        self.canvas.create_text(w/2 - input_w/2, h/2 - 100, text="EMAIL", fill=COLORS["primary"], font=("Segoe UI", 9, "bold"), anchor="w", tags="form")
        self.e = tk.Entry(self.canvas, bg="#000", fg="#fff", insertbackground="#fff", relief="flat", font=FONTS["body"], borderwidth=8)
        self.canvas.create_window(w/2, h/2 - 70, window=self.e, width=input_w, tags="form")
        
        self.canvas.create_text(w/2 - input_w/2, h/2 - 15, text="PASSWORD", fill=COLORS["primary"], font=("Segoe UI", 9, "bold"), anchor="w", tags="form")
        
        # Password field with show/hide toggle
        pwd_frame = tk.Frame(self.canvas, bg="#000")
        self.p = tk.Entry(pwd_frame, show="*", bg="#000", fg="#fff", insertbackground="#fff", relief="flat", font=FONTS["body"], borderwidth=0)
        self.p.pack(side="left", fill="both", expand=True, padx=(8, 0))
        
        self.pwd_visible = False
        pwd_toggle_btn = tk.Button(pwd_frame, text="👁️", bg="#000", fg="#888", relief="flat", bd=0, 
                                   font=("Segoe UI Emoji", 12), cursor="hand2",
                                   command=self.toggle_password_visibility)
        pwd_toggle_btn.pack(side="right", padx=8)
        
        self.canvas.create_window(w/2, h/2 + 15, window=pwd_frame, width=input_w, height=35, tags="form")
        
        # Bind Return key to trigger login
        self.e.bind("<Return>", lambda e: self.login())
        self.p.bind("<Return>", lambda e: self.login())
        
        # Forgot Password
        self.canvas.create_text(w/2 + input_w/2, h/2 + 55, text="Forgot Password?", fill="#888", font=("Segoe UI", 9), anchor="e", tags=("form", "forgot"))
        self.canvas.tag_bind("forgot", "<Button-1>", lambda e: self.forgot_password())
        self.canvas.tag_bind("forgot", "<Enter>", lambda e: self.canvas.itemconfig("forgot", fill=COLORS["primary"]))
        self.canvas.tag_bind("forgot", "<Leave>", lambda e: self.canvas.itemconfig("forgot", fill="#888"))

        # Actions
        self.login_btn = PremiumButton(self.canvas, "LOGIN", self.login, width=input_w, height=50)
        self.canvas.create_window(w/2, h/2 + 110, window=self.login_btn, tags="form")
        
        # Toggle / Register
        reg_tag = "reg_btn"
        admin_tag = "admin_btn"
        self.canvas.create_text(w/2 - input_w/2, h/2 + 160, text="Toggle Admin Mode", fill=COLORS["accent"], font=("Segoe UI", 9), anchor="w", tags=("form", admin_tag))
        self.canvas.tag_bind(admin_tag, "<Button-1>", lambda e: [setattr(self, 'admin_mode', not self.admin_mode), self.render_form_overlay()])
        
        if not self.admin_mode:
            self.canvas.create_text(w/2 + input_w/2, h/2 + 160, text="Register", fill="#888", font=("Segoe UI", 9), anchor="e", tags=("form", reg_tag))
            self.canvas.tag_bind(reg_tag, "<Button-1>", lambda e: self.controller.show_frame("SignupScreen"))
            self.canvas.tag_bind(reg_tag, "<Enter>", lambda e: self.canvas.itemconfig(reg_tag, fill="#fff"))
            self.canvas.tag_bind(reg_tag, "<Leave>", lambda e: self.canvas.itemconfig(reg_tag, fill="#888"))

        back_tag = "back_btn"
        self.canvas.create_text(w/2, h/2 + 210, text="← Return to Home", fill=COLORS["primary"], font=("Segoe UI", 10), tags=("form", back_tag))
        self.canvas.tag_bind(back_tag, "<Button-1>", lambda e: self.controller.show_frame("LandingScreen"))
        self.canvas.tag_bind(back_tag, "<Enter>", lambda e: self.canvas.itemconfig(back_tag, font=("Segoe UI", 10, "underline")))
        self.canvas.tag_bind(back_tag, "<Leave>", lambda e: self.canvas.itemconfig(back_tag, font=("Segoe UI", 10)))
    
    def toggle_password_visibility(self):
        """Toggle password visibility with eye icon"""
        self.pwd_visible = not self.pwd_visible
        self.p.config(show="" if self.pwd_visible else "*")

    def forgot_password(self):
        email = self.e.get().strip()
        self.controller.forgot_email = email
        self.controller.show_frame("ForgotPasswordScreen")

    def login(self):
        email = self.e.get().strip().lower()
        pwd = self.p.get().strip()
        print(f"[LoginDebug] Attempting login: email='{email}', pwd_len={len(pwd)}")
        users = load_users()
        print(f"[LoginDebug] Loaded {len(users)} users from USERS_PATH ({USERS_PATH.name})")
        
        # Check database match
        u = next((u for u in users if u["email"].lower() == email and u["password"] == pwd), None)
        
        # Additional convenience fallback for administrator
        if not u and email == "admin@moodoutlaw.com" and pwd == "admin@123":
            u = next((u for u in users if u["email"].lower() == "admin@moodoutlaw.com"), None)
            
        if u:
            print(f"[LoginDebug] Found matching user: {u.get('name')}, role='{u.get('role')}', status='{u.get('status')}'")
            if self.admin_mode and u.get("role") != "admin":
                messagebox.showerror("Access Denied", "This identity does not have administrator clearance.")
                return
            self.controller.current_user = u
            self.controller.show_frame("AdminDashboard" if u["role"] == "admin" else "HomeScreen")
        else:
            print("[LoginDebug] No matching user found in database.")
            messagebox.showerror("Neural Link Error", "Invalid identifier or protocol. Access denied.")

class SignupScreen(tk.Frame):
    def __init__(self, parent, controller):
        super().__init__(parent, bg=COLORS["bg"])
        self.controller = controller
        
        self.canvas = tk.Canvas(self, bg=COLORS["bg"], highlightthickness=0)
        self.canvas.pack(fill="both", expand=True)
        
        self.raw_bg = None
        self.bind("<Configure>", self.on_resize)
        self.load_background()

    def load_background(self):
        try:
            bg_path = SEARCHRESULT_BG_PATH if SEARCHRESULT_BG_PATH.exists() else LOGIN_BG_PATH
            if bg_path.exists():
                self.raw_bg = Image.open(bg_path)
                self.update_bg()
            else:
                self.render_form_overlay()
        except: self.render_form_overlay()

    def update_bg(self):
        w, h = self.winfo_width(), self.winfo_height()
        if w > 1 and h > 1:
            if self.raw_bg:
                img = self.raw_bg.resize((w, h), Image.Resampling.LANCZOS)
                img = ImageEnhance.Brightness(img).enhance(0.45)
                self.bg_photo = ImageTk.PhotoImage(img)
                self.canvas.create_image(0, 0, image=self.bg_photo, anchor="nw")
            self.render_form_overlay()

    def on_resize(self, e): self.update_bg()

    def render_form_overlay(self):
        self.canvas.delete("form")
        self.render_form()

    def render_form(self):
        w, h = self.winfo_width(), self.winfo_height()
        if w < 10: return
        
        y = h/2 - 240
        self.logo_photo = prepare_shaped_logo(LOGO_PATH, (100, 100), radius=25)
        if self.logo_photo:
            self.canvas.create_image(w/2, y, image=self.logo_photo, tags="form")
        else:
            self.canvas.create_text(w/2, y, text="⚡", font=("Segoe UI Emoji", 24), fill=COLORS["primary"], tags="form")
        
        y += 70
        self.canvas.create_text(w/2, y, text="CREATE NEW ACCOUNT", fill=COLORS["primary"], font=("Segoe UI", 11, "bold"), tags="form")
        
        # Inputs (True Floating Labels & Tactical Inputs)
        input_w = 320
        
        y += 50
        self.canvas.create_text(w/2 - input_w/2, y - 30, text="NAME", fill=COLORS["primary"], font=("Segoe UI", 9, "bold"), anchor="w", tags="form")
        self.u = tk.Entry(self.canvas, bg="#000", fg="#fff", insertbackground="#fff", relief="flat", font=FONTS["body"], borderwidth=8)
        self.canvas.create_window(w/2, y, window=self.u, width=input_w, tags="form")
        
        y += 75
        self.canvas.create_text(w/2 - input_w/2, y - 30, text="EMAIL", fill=COLORS["primary"], font=("Segoe UI", 9, "bold"), anchor="w", tags="form")
        self.e = tk.Entry(self.canvas, bg="#000", fg="#fff", insertbackground="#fff", relief="flat", font=FONTS["body"], borderwidth=8)
        self.canvas.create_window(w/2, y, window=self.e, width=input_w, tags="form")
        
        y += 75
        self.canvas.create_text(w/2 - input_w/2, y - 30, text="PASSWORD", fill=COLORS["primary"], font=("Segoe UI", 9, "bold"), anchor="w", tags="form")
        self.p = tk.Entry(self.canvas, show="*", bg="#000", fg="#fff", insertbackground="#fff", relief="flat", font=FONTS["body"], borderwidth=8)
        self.canvas.create_window(w/2, y, window=self.p, width=input_w, tags="form")
        
        y += 75
        self.canvas.create_text(w/2 - input_w/2, y - 30, text="AGE (NUMBER)", fill=COLORS["primary"], font=("Segoe UI", 9, "bold"), anchor="w", tags="form")
        self.age = tk.Entry(self.canvas, bg="#000", fg="#fff", insertbackground="#fff", relief="flat", font=FONTS["body"], borderwidth=8)
        self.canvas.create_window(w/2, y, window=self.age, width=input_w, tags="form")
        
        # Bind Return key to trigger signup
        self.u.bind("<Return>", lambda e: self.signup())
        self.e.bind("<Return>", lambda e: self.signup())
        self.p.bind("<Return>", lambda e: self.signup())
        self.age.bind("<Return>", lambda e: self.signup())
        
        y += 55
        self.canvas.create_text(w/2 - input_w/2, y, text="GENDER IDENTITY", fill=COLORS["primary"], font=("Segoe UI", 9, "bold"), anchor="w", tags="form")
        
        y += 45
        self.gender_var = tk.StringVar(value="Male")
        self.gender_selector = ChoiceSelector(self.canvas, self.gender_var, [("Male", "👨", "Male"), ("Female", "👩", "Female"), ("Other", "🌈", "Other")])
        self.canvas.create_window(w/2, y, window=self.gender_selector, width=input_w, tags="form")
        
        # Actions
        y += 80
        self.signup_btn = PremiumButton(self.canvas, "SIGN UP", self.signup, width=input_w, height=50)
        self.canvas.create_window(w/2, y, window=self.signup_btn, tags="form")
        
        y += 50
        log_tag = "login_link"
        self.canvas.create_text(w/2, y, text="Already have an account? Login", fill="#888", font=("Segoe UI", 9), tags=("form", log_tag))
        self.canvas.tag_bind(log_tag, "<Button-1>", lambda e: self.controller.show_frame("LoginScreen"))
        self.canvas.tag_bind(log_tag, "<Enter>", lambda e: self.canvas.itemconfig(log_tag, fill="#fff"))
        self.canvas.tag_bind(log_tag, "<Leave>", lambda e: self.canvas.itemconfig(log_tag, fill="#888"))
        
        y += 35
        back_tag = "back_link"
        self.canvas.create_text(w/2, y, text="← Return to Home", fill=COLORS["primary"], font=("Segoe UI", 9), tags=("form", back_tag))
        self.canvas.tag_bind(back_tag, "<Button-1>", lambda e: self.controller.show_frame("LandingScreen"))
        self.canvas.tag_bind(back_tag, "<Enter>", lambda e: self.canvas.itemconfig(back_tag, font=("Segoe UI", 9, "underline")))
        self.canvas.tag_bind(back_tag, "<Leave>", lambda e: self.canvas.itemconfig(back_tag, font=("Segoe UI", 9)))

    def signup(self):
        name, email, pwd, age_str = self.u.get().strip(), self.e.get().strip(), self.p.get(), self.age.get().strip()
        gender = self.gender_var.get()
        if not (name and email and pwd and age_str):
            messagebox.showwarning("Neural Gap", "All identity fields must be synchronized.")
            return

        try:
            age = int(age_str)
            if age < 0 or age > 120: raise ValueError
        except ValueError:
            messagebox.showerror("Neural Error", "Please provide a valid biological age (0-120).")
            return

        # Map to dataset age groups
        if age <= 12: age_group = "Kids"
        elif age <= 17: age_group = "Teen"
        elif age <= 25: age_group = "Young Adult"
        else: age_group = "Adult"
        
        users = load_users()
        if any(u.get('email', '').lower() == email.lower() for u in users):
            messagebox.showerror("Conflict", "This email is already registered in the neural grid.")
            return

        new_id = max([u.get('id', 0) for u in users] + [0]) + 1
        users.append({
            "id": new_id,
            "name": name, 
            "email": email, 
            "password": pwd, 
            "age": age,
            "age_group": age_group,
            "gender": gender,
            "role": "user", 
            "status": "active"
        })
        save_users(users)
        messagebox.showinfo("Neural Link Active", "Identity initialized. You may now connect to the Grid.")
        self.controller.show_frame("LoginScreen")

class ForgotPasswordScreen(tk.Frame):
    def __init__(self, parent, controller):
        super().__init__(parent, bg=COLORS["bg"])
        self.controller = controller
        
        self.canvas = tk.Canvas(self, bg=COLORS["bg"], highlightthickness=0)
        self.canvas.pack(fill="both", expand=True)
        
        self.raw_bg = None
        self.bind("<Configure>", self.on_resize)
        self.load_background()

    def load_background(self):
        try:
            bg_path = SEARCHRESULT_BG_PATH if SEARCHRESULT_BG_PATH.exists() else LOGIN_BG_PATH
            if bg_path.exists():
                self.raw_bg = Image.open(bg_path)
                self.update_bg()
            else:
                self.render_form_overlay()
        except: self.render_form_overlay()

    def update_bg(self):
        w, h = self.winfo_width(), self.winfo_height()
        if w > 1 and h > 1:
            if self.raw_bg:
                img = self.raw_bg.resize((w, h), Image.Resampling.LANCZOS)
                img = ImageEnhance.Brightness(img).enhance(0.45)
                self.bg_photo = ImageTk.PhotoImage(img)
                self.canvas.create_image(0, 0, image=self.bg_photo, anchor="nw")
            self.render_form_overlay()

    def on_resize(self, e): self.update_bg()

    def render_form_overlay(self):
        self.canvas.delete("form")
        w, h = self.winfo_width(), self.winfo_height()
        self.form_frame = tk.Frame(self.canvas, bg=COLORS["bg"], padx=40, pady=30, highlightthickness=1, highlightbackground=COLORS["primary"])
        self.canvas.create_window(w/2, h/2, window=self.form_frame, anchor="center", tags="form")
        self.render_form()

    def render_form(self):
        brand_f = tk.Frame(self.form_frame, bg=COLORS["bg"])
        brand_f.pack(pady=(0, 5))
        
        self.logo_photo = prepare_shaped_logo(LOGO_PATH, (100, 100), radius=25)
        if self.logo_photo:
            tk.Label(brand_f, image=self.logo_photo, bg=COLORS["bg"]).pack()
        else:
            tk.Label(brand_f, text="🔑", font=("Segoe UI Emoji", 24), fg=COLORS["primary"], bg=COLORS["bg"]).pack()
        
        tk.Label(self.form_frame, text="RESET PASSWORD", fg=COLORS["primary"], bg=COLORS["bg"], font=("Segoe UI", 10, "bold")).pack(pady=(5, 15))
        
        self.e = PremiumEntry(self.form_frame, "Email")
        self.e.pack(fill="x", pady=5)

        
        self.p = PremiumEntry(self.form_frame, "New Password", show="*")
        self.p.pack(fill="x", pady=5)
        
        self.cp = PremiumEntry(self.form_frame, "Confirm New Password", show="*")
        self.cp.pack(fill="x", pady=5)
        
        # Actions
        PremiumButton(self.form_frame, "RESET PASSWORD", self.reset_password, width=350, height=50).pack(pady=(20, 10))
        
        tk.Button(self.form_frame, text="Remembered? Return to Login", bg=COLORS["bg"], fg=COLORS["text_dim"], relief="flat", font=("Segoe UI", 9),
                  command=lambda: self.controller.show_frame("LoginScreen")).pack()
        
    def reset_password(self):
        email = self.controller.forgot_email if getattr(self.controller, 'forgot_email', None) else self.e.get().strip()
        pwd, cpwd = self.p.get(), self.cp.get()
        if not (email and pwd and cpwd):
            messagebox.showwarning("Neural Gap", "All fields must be completed.")
            return
            
        if pwd != cpwd:
            messagebox.showerror("Protocol Mismatch", "Passwords do not match.")
            return
        
        users = load_users()
        user_found = False
        for u in users:
            if u["email"].lower() == email.lower():
                u["password"] = pwd
                user_found = True
                break
                
        if user_found:
            save_users(users)
            messagebox.showinfo("Protocol Updated", "Your password has been successfully reset. You may now login.")
            self.controller.show_frame("LoginScreen")
        else:
            messagebox.showerror("Identity Not Found", "No identity linked to this Grid Identifier.")

class HomeScreen(tk.Frame):
    def __init__(self, parent, controller):
        super().__init__(parent, bg=COLORS["bg"])
        self.controller = controller
        Sidebar(self, controller)
        
        # Main container
        canv = tk.Canvas(self, bg=COLORS["bg"], highlightthickness=0)
        canv.pack(side="left", fill="both", expand=True)
        
        self.canv = canv
        self.raw_bg = None
        self.bind("<Configure>", self.on_resize)
        self.load_background()

    def load_background(self):
        try:
            if DASHBOARD_BG_PATH.exists():
                self.raw_bg = Image.open(DASHBOARD_BG_PATH)
                self.update_bg()
            else:
                self.render_dashboard_content()
        except: self.render_dashboard_content()

    def update_bg(self):
        w, h = self.winfo_width(), self.winfo_height()
        if w > 1 and h > 1:
            self.canv.delete("bg")
            if self.raw_bg:
                img = self.raw_bg.resize((w, h), Image.Resampling.LANCZOS)
                img = ImageEnhance.Brightness(img).enhance(0.2)
                self.bg_photo = ImageTk.PhotoImage(img)
                self.canv.create_image(0, 0, image=self.bg_photo, anchor="nw", tags="bg")
            self.render_dashboard_content()

    def on_resize(self, e): self.update_bg()

    def render_dashboard_content(self):
        self.canv.delete("content")
        w, h = self.winfo_width(), self.winfo_height()
        u = self.controller.current_user or {"name": "Outlaw"}
        
        # Search Pill
        search_bg = "#0f0f0f"
        search_w, search_h = 500, 45
        self.canv.create_oval(w/2 - search_w/2, 30, w/2 - search_w/2 + search_h, 30 + search_h, fill=search_bg, outline="#cc0000", tags="content")
        self.canv.create_oval(w/2 + search_w/2 - search_h, 30, w/2 + search_w/2, 30 + search_h, fill=search_bg, outline="#cc0000", tags="content")
        self.canv.create_rectangle(w/2 - search_w/2 + search_h/2, 30, w/2 + search_w/2 - search_h/2, 30 + search_h, fill=search_bg, outline="#cc0000", width=0, tags="content")
        self.canv.create_text(w/2 - search_w/2 + 30, 52, text="🔍", fill="#cc0000", font=("Segoe UI Emoji", 12), tags="content")
        
        self.search_entry = tk.Entry(self.canv, bg=search_bg, fg="#fff", insertbackground="#fff", relief="flat", font=("Segoe UI", 11))
        self.canv.create_window(w/2 + 25, 52, window=self.search_entry, width=380, height=30, tags="content")
        self.search_entry.insert(0, "Search for games, moods, or features...")
        
        # Suggestion Overlay Container
        self.sugg_f = tk.Frame(self.canv, bg="#0a0a0a", highlightthickness=1, highlightbackground="#333")
        self.sugg_id = None

        def show_sugg(matches):
            if self.sugg_id: self.canv.delete(self.sugg_id)
            for widget in self.sugg_f.winfo_children(): widget.destroy()
            
            for m in matches:
                lbl = tk.Label(self.sugg_f, text=m, fg="#ccc", bg="#0a0a0a", font=("Segoe UI", 10), padx=20, pady=8, anchor="w", cursor="hand2")
                lbl.pack(fill="x")
                def on_enter(e, l=lbl): l.configure(bg="#222", fg="#fff")
                def on_leave(e, l=lbl): l.configure(bg="#0a0a0a", fg="#ccc")
                def on_click(e, val=m):
                    self.search_entry.delete(0, 'end')
                    self.search_entry.insert(0, val)
                    self.search_game()
                    hide_sugg()
                lbl.bind("<Enter>", on_enter); lbl.bind("<Leave>", on_leave); lbl.bind("<Button-1>", on_click)
            
            self.sugg_id = self.canv.create_window(w/2, 80, window=self.sugg_f, width=search_w-10, anchor="n", tags="content")

        def hide_sugg():
            if self.sugg_id: self.canv.delete(self.sugg_id); self.sugg_id = None

        def on_key(e):
            q = self.search_entry.get().strip().lower()
            if not q or q == "search for games, moods, or features...":
                hide_sugg(); return
            
            matches = []
            if not GAMES_DATA.empty:
                # Prioritize Game Names
                matches += GAMES_DATA[GAMES_DATA["Game_Name"].str.lower().str.startswith(q, na=False)]["Game_Name"].tolist()
                # Then contains
                if len(matches) < 5:
                    matches += GAMES_DATA[GAMES_DATA["Game_Name"].str.lower().str.contains(q, na=False) & ~GAMES_DATA["Game_Name"].str.lower().str.startswith(q, na=False)]["Game_Name"].tolist()
                
            matches = list(dict.fromkeys(matches))[:6] # Unique items
            if matches: show_sugg(matches)
            else: hide_sugg()

        self.search_entry.bind("<FocusIn>", lambda e: self.search_entry.delete(0, 'end') if self.search_entry.get() == "Search for games, moods, or features..." else None)
        self.search_entry.bind("<KeyRelease>", on_key)
        self.search_entry.bind("<Return>", lambda e: [hide_sugg(), self.search_game()])

        # User Profile (Top Right - Floating)
        profile_f = tk.Frame(self.canv, bg="#0a0a0a", highlightthickness=0, cursor="hand2")
        self.canv.create_window(w - 180, 52, window=profile_f, anchor="center", tags="content")
        
        self.u_logo = prepare_shaped_logo(LOGO_PATH, (35, 35), circular=True)
        if self.u_logo:
            tk.Label(profile_f, image=self.u_logo, bg="#0a0a0a").pack(side="left", padx=(0, 10))
        else:
            tk.Label(profile_f, text="👤", font=("Segoe UI Emoji", 16), fg="#cc0000", bg="#0a0a0a").pack(side="left", padx=(0, 10))
            
        txt_f = tk.Frame(profile_f, bg="#0a0a0a")
        txt_f.pack(side="left")
        tk.Label(txt_f, text="Welcome,", font=("Segoe UI", 8), bg="#0a0a0a", fg="#999", anchor="w").pack(anchor="w")
        tk.Label(txt_f, text=u['name'].split()[0].title(), font=("Segoe UI", 10, "bold"), bg="#0a0a0a", fg="#fff", anchor="w").pack(anchor="w")

        profile_f.bind("<Button-1>", lambda e: self.controller.show_frame("ProfileScreen"))
        def p_enter(e):
            for child in [profile_f, txt_f] + list(profile_f.winfo_children()) + list(txt_f.winfo_children()):
                try: child.configure(bg="#111")
                except: pass
        def p_leave(e):
            for child in [profile_f, txt_f] + list(profile_f.winfo_children()) + list(txt_f.winfo_children()):
                try: child.configure(bg="#0a0a0a")
                except: pass
        profile_f.bind("<Enter>", p_enter)
        profile_f.bind("<Leave>", p_leave)

        # --- Hero Section ---
        self.canv.create_text(w/2, 160, text="NEURAL INTERFACE", fill="#cc0000", font=("Segoe UI", 12, "bold"), tags="content")
        self.canv.create_text(w/2 - 110, 220, text="MOOD", fill="#fff", font=("Impact", 72), anchor="e", tags="content")
        self.canv.create_text(w/2 - 90, 220, text="OUTLAW", fill="#cc0000", font=("Impact", 72), anchor="w", tags="content")
        self.canv.create_text(w/2, 290, text="Sync your emotions with the perfect gaming experience.", fill="#888", font=("Segoe UI", 14), tags="content")

        # --- Floating Module Cards ---
        card_w, gap = 300, 30
        total_w = (card_w * 3) + (gap * 2)
        start_x = w/2 - total_w/2 + card_w/2
        y_pos = 350 # Fixed starting Y below hero
        
        modules = [
            ("QUICK SCAN", "⚡", "Instant mood detection and game matching.", "QuickMoodScreen", "START SCAN"),
            ("MOOD TEST", "🧠", "Deep neural analysis of your current state.", "MoodTestScreen", "TAKE TEST"),
            ("AI CHAT", "💬", "Conversational AI for personal suggestions.", "AIAssistantScreen", "START CHAT")
        ]
        
        for i, (t, icon, d, name, btn_text) in enumerate(modules):
            x = start_x + i * (card_w + gap)
            self.add_card(self.canv, x, y_pos, t, icon, d, name, btn_text)
        
        # --- Mood Related Section ---
        # Place this much lower on the canvas
        mood_f = tk.Frame(self.canv, bg=COLORS["bg"])
        self.canv.create_window(w/2, h + 100, window=mood_f, anchor="n", tags="content") # Off-screen unless we had scrolling, but let's keep it tidy
        
        # For now, let's just make the main 3 cards visible as requested

        # --- Gaming Consoles ---
        cons_f = tk.Frame(mood_f, bg=COLORS["bg"], pady=30)
        cons_f.pack(fill="x")
        
        cons_inner = tk.Frame(cons_f, bg=COLORS["bg"])
        cons_inner.pack(anchor="center")
        
        consoles = [("🎮", "PLAYSTATION 5"), ("🕹️", "XBOX SERIES X"), ("💻", "PC GAMING"), ("📱", "MOBILE CLOUD")]
        for i, (icon, name) in enumerate(consoles):
            f = tk.Frame(cons_inner, bg=COLORS["bg"], padx=20)
            f.pack(side="left")
            tk.Label(f, text=icon, font=("Segoe UI Emoji", 24), bg=COLORS["bg"], fg=COLORS["text"]).pack(side="left")
            tk.Label(f, text=name, font=("Segoe UI", 10, "bold"), bg=COLORS["bg"], fg=COLORS["text_dim"]).pack(side="left", padx=(10, 0))

    def search_game(self):
        query = self.search_entry.get().strip().lower()
        if not query:
            messagebox.showwarning("Search Input", "Please enter a game name to search.")
            return
            
        if GAMES_DATA.empty:
            messagebox.showerror("Database Error", "Neural game records not available.")
            return
            
        # Search across multiple columns (Name, Mood, Genre, Age Group)
        mask = (
            GAMES_DATA["Game_Name"].str.lower().str.contains(query, na=False) |
            GAMES_DATA["Mood"].str.lower().str.contains(query, na=False) |
            GAMES_DATA["Genre"].str.lower().str.contains(query, na=False) |
            GAMES_DATA["Age_Group"].str.lower().str.contains(query, na=False)
        )
        results = GAMES_DATA[mask]
        
        if len(results) == 0:
            messagebox.showinfo("Search Results", f"No games found matching '{query}'.")
        elif len(results) == 1:
            self.controller.show_frame("GameDetailScreen", game=results.iloc[0])
        else:
            # If multiple, show in ResultScreen but with a different title/context
            self.controller.show_frame("ResultScreen", mood=f"Search: {query}", games_df=results.head(10))

    def add_card(self, canvas, x, y, t, i, d, name, btn_text="START"):
        card_w, card_h = 300, 350
        tag = f"card_{name}"
        
        # Hitbox (Transparent)
        canvas.create_rectangle(x - card_w/2, y, x + card_w/2, y + card_h, fill="", outline="", tags=("content", tag))
        
        # Icon
        icon_id = canvas.create_text(x, y + 60, text=i, font=("Segoe UI Emoji", 54), fill="#cc0000", tags=("content", tag))
        
        # Title
        title_id = canvas.create_text(x, y + 140, text=t, font=("Impact", 28), fill="white", tags=("content", tag))
        
        # Description
        desc_id = canvas.create_text(x, y + 210, text=d, font=("Segoe UI", 11), fill="#888", width=260, justify="center", tags=("content", tag))
        
        # Button Glow (Simulated)
        btn_tag = f"btn_{tag}"
        btn_rect = canvas.create_rectangle(x - 80, y + 280, x + 80, y + 330, outline="#cc0000", width=1, tags=("content", tag, btn_tag))
        btn_txt = canvas.create_text(x, y + 305, text=f"{btn_text} →", font=("Segoe UI", 10, "bold"), fill="white", tags=("content", tag, btn_tag))
        
        def on_enter(e):
            canvas.itemconfig(icon_id, font=("Segoe UI Emoji", 64))
            canvas.itemconfig(title_id, fill="#cc0000")
            canvas.itemconfig(btn_rect, width=2, outline="#fff")
            canvas.itemconfig(btn_txt, fill="#cc0000")
            
        def on_leave(e):
            canvas.itemconfig(icon_id, font=("Segoe UI Emoji", 54))
            canvas.itemconfig(title_id, fill="white")
            canvas.itemconfig(btn_rect, width=1, outline="#cc0000")
            canvas.itemconfig(btn_txt, fill="white")
            
        canvas.tag_bind(tag, "<Enter>", on_enter)
        canvas.tag_bind(tag, "<Leave>", on_leave)
        canvas.tag_bind(tag, "<Button-1>", lambda e: self.controller.show_frame(name))


# --- Interactive Modules (Fixed Logic) ---

class QuickMoodScreen(tk.Frame):
    def __init__(self, parent, controller):
        super().__init__(parent, bg="#000000")
        self.controller = controller
        self.selected_mood = None
        
        # Determine default age group index
        age_map = {"Kids": 0, "Teen": 1, "Young Adult": 2, "Adult": 3}
        default_age_idx = age_map.get(self.controller.current_user.get("age_group", "Adult"), 2)
        self.age_var = tk.IntVar(value=default_age_idx)
        self.gender_var = tk.StringVar(value=self.controller.current_user.get("gender", "Male"))
        
        self.canv = tk.Canvas(self, bg="#000000", highlightthickness=0)
        self.sb = tk.Scrollbar(self, orient="vertical", command=self.canv.yview)
        self.canv.configure(yscrollcommand=self.on_scroll)
        
        self.sb.pack(side="right", fill="y")
        self.canv.pack(side="left", fill="both", expand=True)
        
        self.raw_bg = None
        self.bind("<Configure>", self.on_resize)
        self.canv.bind_all("<MouseWheel>", lambda e: self.canv.yview_scroll(int(-1*(e.delta/120)), "units"))
        self.load_background()

    def on_scroll(self, first, last):
        self.sb.set(first, last)
        if hasattr(self, "bg_photo") and self.bg_photo:
            w, h = self.winfo_width(), self.winfo_height()
            self.canv.coords("bg", self.canv.canvasx(w/2), self.canv.canvasy(h/2))

    def load_background(self):
        try:
            if QUICK_SCAN_BG_PATH.exists():
                self.raw_bg = Image.open(QUICK_SCAN_BG_PATH)
                self.update_bg()
            else: self.render_content()
        except: self.render_content()

    def update_bg(self):
        w, h = self.winfo_width(), self.winfo_height()
        if w > 1 and h > 1:
            self.canv.delete("bg")
            if self.raw_bg:
                # Aspect-ratio preserving 'Cover' logic
                iw, ih = self.raw_bg.size
                ratio = max(w/iw, h/ih)
                nw, nh = int(iw * ratio), int(ih * ratio)
                img = self.raw_bg.resize((nw, nh), Image.Resampling.LANCZOS)
                img = ImageEnhance.Brightness(img).enhance(0.2)
                self.bg_photo = ImageTk.PhotoImage(img)
                # Center the image
                self.canv.create_image(w/2, h/2, image=self.bg_photo, anchor="center", tags="bg")
            self.render_content()

    def on_resize(self, e): self.update_bg()

    def render_content(self):
        self.canv.delete("content")
        w, h = self.winfo_width(), self.winfo_height()
        if w < 10: return

        if self.selected_mood is None:
            self.render_mood_selection(w, h)
        else:
            self.render_level_selection(w, h)

    def render_mood_selection(self, w, h):
        # Header (Direct Canvas Placement)
        self.canv.create_text(w/2, 60, text="⚡", font=("Segoe UI Symbol", 42), fill="#ff3b3b", tags="content")
        
        # Title
        self.canv.create_text(w/2, 120, text="QUICK ", font=("Impact", 42), fill="white", anchor="e", tags="content")
        self.canv.create_text(w/2, 120, text="SCAN", font=("Impact", 42), fill="#ff3b3b", anchor="w", tags="content")
        
        # Subtitle
        self.canv.create_text(w/2, 175, text="Select your current vibe for instant game matches.", 
                              font=("Segoe UI", 11), fill="#888", tags="content")

        moods = [
            ("Happy", "😊", "#10b981"), ("Excited", "🤩", "#f59e0b"), 
            ("Relaxed", "😌", "#06b6d4"), ("Bored", "😐", "#a855f7"), 
            ("Sad", "😢", "#3b82f6"), ("Angry", "😠", "#ef4444"), 
            ("Stressed", "😰", "#ec4899"), ("Focused", "🧠", "#6366f1")
        ]
        
        card_w, card_h = 240, 240
        start_y = 200
        for i, (m_val, icon, color) in enumerate(moods):
            col = i % 4
            row = i // 4
            # Center the 4-column grid
            grid_w = 4 * card_w + 3 * 20
            start_x = (w - grid_w) / 2
            x = start_x + col * (card_w + 20)
            y = start_y + row * (card_h + 20)
            
            # Create a transparent hit-box for interaction
            tag = f"mood_{m_val}"
            hitbox = self.canv.create_rectangle(x, y, x + card_w, y + card_h, fill="", outline="", tags=("content", tag))
            
            # Floating Emoji
            emoji_id = self.canv.create_text(x + card_w/2, y + card_h/2 - 20, text=icon, 
                                             font=("Segoe UI Symbol", 64), fill="white", tags=("content", tag))
            
            # Mood Label
            label_id = self.canv.create_text(x + card_w/2, y + card_h/2 + 50, text=m_val.upper(), 
                                             fill=color, font=("Impact", 20), tags=("content", tag))
            
            # Subtle Glow/Underline for Hover
            glow = self.canv.create_line(x + 60, y + card_h - 40, x + card_w - 60, y + card_h - 40, 
                                         fill=color, width=3, state="hidden", tags=("content", tag, f"glow_{tag}"))
            
            def make_hover(t=tag, cid=emoji_id, lid=label_id, gid=f"glow_{tag}"):
                def on_enter(e):
                    self.canv.itemconfig(cid, font=("Segoe UI Symbol", 72))
                    self.canv.itemconfig(lid, font=("Impact", 24))
                    self.canv.itemconfig(gid, state="normal")
                def on_leave(e):
                    self.canv.itemconfig(cid, font=("Segoe UI Symbol", 64))
                    self.canv.itemconfig(lid, font=("Impact", 20))
                    self.canv.itemconfig(gid, state="hidden")
                return on_enter, on_leave

            enter_cb, leave_cb = make_hover()
            self.canv.tag_bind(tag, "<Enter>", enter_cb)
            self.canv.tag_bind(tag, "<Leave>", leave_cb)
            self.canv.tag_bind(tag, "<Button-1>", lambda e, v=m_val: self.select_mood(v))

        # Footer Actions
        footer = tk.Frame(self.canv, bg="#000000", pady=30)
        PremiumButton(footer, "← BACK TO HUB", lambda: self.controller.show_frame("HomeScreen"), width=250).pack()
        
        footer_y = start_y + 2 * (card_h + 20) + 40
        self.canv.create_window(w/2, footer_y, window=footer, anchor="n", tags="content")
        self.canv.configure(scrollregion=(0, 0, w, footer_y + 150))

    def render_level_selection(self, w, h):
        # Header
        self.canv.create_text(w/2, 60, text="📶", font=("Segoe UI Symbol", 42), fill="#ff3b3b", tags="content")
        
        # Title
        self.canv.create_text(w/2, 120, text="SELECT ", font=("Impact", 42), fill="white", anchor="e", tags="content")
        self.canv.create_text(w/2, 120, text="INTENSITY", font=("Impact", 42), fill="#ff3b3b", anchor="w", tags="content")
        
        # Subtitle
        m_info = MOOD_METADATA.get(self.selected_mood, MOOD_METADATA["Unknown"])
        
        # Identity Authentication Container (Side-by-Side)
        ident_f = tk.Frame(self.canv, bg=COLORS["bg"], pady=10)
        
        # Age Factor
        age_f = tk.Frame(ident_f, bg="#0a0a0a", padx=30, pady=15, highlightthickness=1, highlightbackground="#222")
        age_f.pack(side="left", padx=15)
        tk.Label(age_f, text="NEURAL IDENTITY AUTHENTICATION", fg="#555", bg="#0a0a0a", font=("Segoe UI", 8, "bold")).pack(pady=(0, 15))
        
        btn_container = tk.Frame(age_f, bg="#0a0a0a")
        btn_container.pack()
        
        ages_config = [("Kids", "👶", 0), ("Teen", "🎒", 1), ("Y-Adult", "🎓", 2), ("Adult", "👔", 3)]
        self.age_btns = []
        
        def select_age(val):
            self.age_var.set(val)
            update_age_ui()

        def update_age_ui():
            current = self.age_var.get()
            for i, (btn, icon_lbl, txt_lbl, outer) in enumerate(self.age_btns):
                col = COLORS["primary"] if i == current else "#222"
                fg = "#fff" if i == current else "#444"
                outer.configure(bg=col)
                icon_lbl.configure(fg=fg); txt_lbl.configure(fg=fg)

        for label, icon, val in ages_config:
            outer = tk.Frame(btn_container, bg="#222", padx=1, pady=1)
            outer.pack(side="left", padx=5)
            f = tk.Frame(outer, bg="#0a0a0a", padx=15, pady=8, cursor="hand2")
            f.pack()
            i_l = tk.Label(f, text=icon, font=("Segoe UI Emoji", 18), bg="#0a0a0a", fg="#444")
            i_l.pack()
            t_l = tk.Label(f, text=label.upper(), font=("Segoe UI", 7, "bold"), bg="#0a0a0a", fg="#444")
            t_l.pack()
            
            def bind_btn(widget, v=val, out=outer):
                widget.bind("<Enter>", lambda e: out.configure(bg="#666") if self.age_var.get() != v else None)
                widget.bind("<Leave>", lambda e: out.configure(bg="#222") if self.age_var.get() != v else None)
                widget.bind("<Button-1>", lambda e: select_age(v))
            bind_btn(f); bind_btn(i_l); bind_btn(t_l)
            self.age_btns.append((f, i_l, t_l, outer))
        update_age_ui()

        # Gender Factor
        gen_f = tk.Frame(ident_f, bg="#0a0a0a", padx=30, pady=15, highlightthickness=1, highlightbackground="#222")
        gen_f.pack(side="left", padx=15)
        tk.Label(gen_f, text="GENDER IDENTITY AUTHENTICATION", fg="#555", bg="#0a0a0a", font=("Segoe UI", 8, "bold")).pack(pady=(0, 15))
        
        gen_selector = ChoiceSelector(gen_f, self.gender_var, [("Male", "👨", "Male"), ("Female", "👩", "Female"), ("Other", "🌈", "Other")])
        gen_selector.pack()
        
        self.canv.create_window(w/2, 170, window=ident_f, anchor="n", tags="content")

        # Subtitle
        self.canv.create_text(w/2, 340, text=f"MOOD DETECTED: {m_info['icon']} {self.selected_mood.upper()} | SELECT INTENSITY", 
                                font=("Segoe UI", 10, "bold"), fill="#666", tags="content")

        levels = [
            ("LOW", "🔈", "#10b981"), 
            ("MEDIUM", "🔉", "#3b82f6"), 
            ("HIGH", "🔊", "#ef4444")
        ]
        
        card_w, card_h = 300, 300
        start_y = 470
        grid_w = 3 * card_w + 2 * 30
        start_x = (w - grid_w) / 2
        
        for i, (l_val, icon, color) in enumerate(levels):
            x = start_x + i * (card_w + 30)
            
            outer = tk.Frame(self.canv, bg="#222", padx=1, pady=1)
            inner = tk.Frame(outer, bg="#0a0a0a", padx=20, pady=40, cursor="hand2")
            inner.pack(fill="both", expand=True)
            
            tk.Label(inner, text=icon, font=("Segoe UI Emoji", 56), bg="#0a0a0a", fg="#fff").pack(pady=(0, 20))
            tk.Label(inner, text=l_val, fg=color, bg="#0a0a0a", font=("Impact", 32)).pack()
            tk.Label(inner, text="INTENSITY", fg="#555", bg="#0a0a0a", font=("Segoe UI", 10, "bold")).pack()
            
            def bind_events(widget, out=outer, col=color, val=l_val, inn=inner):
                widget.bind("<Enter>", lambda e: [out.configure(bg=col), inn.configure(bg="#111")])
                widget.bind("<Leave>", lambda e: [out.configure(bg="#222"), inn.configure(bg="#0a0a0a")])
                widget.bind("<Button-1>", lambda e: self.predict(self.selected_mood, val))
            
            bind_events(inner); bind_events(outer)
            for child in inner.winfo_children(): bind_events(child)
            
            self.canv.create_window(x, start_y, window=outer, width=card_w, height=card_h, anchor="nw", tags="content")

        # Footer Actions
        footer = tk.Frame(self.canv, bg="#000000", pady=30)
        PremiumButton(footer, "← RE-SELECT MOOD", self.reset_scan, width=250, color="#1a1a1a").pack()
        
        footer_y = start_y + card_h + 80
        self.canv.create_window(w/2, footer_y, window=footer, anchor="n", tags="content")
        self.canv.configure(scrollregion=(0, 0, w, footer_y + 150))

    def select_mood(self, m):
        self.selected_mood = m
        self.render_content()

    def reset_scan(self):
        self.selected_mood = None
        self.render_content()

    def predict(self, m, level): 
        if GAMES_DATA.empty:
            messagebox.showerror("Database Error", "Neural game records not available.")
            return
        
        # Show loading screen
        self.controller.show_frame("LoadingScreen")
        
        # Set callback to process when loading completes
        self.controller.current_frame.set_on_complete(lambda: self._process_prediction(m, level))
    
    def _process_prediction(self, m, level):
        mood_matches = GAMES_DATA[GAMES_DATA["Mood"].str.contains(m, case=False, na=False)]
        
        # Age-based filtering (Using selected Neural Identity)
        age_idx = self.age_var.get()
        target_age_group = ["Kids", "Teen", "Young Adult", "Adult"][age_idx]
        
        age_matches = mood_matches[mood_matches["Age_Group"].str.contains(target_age_group, case=False, na=False)]
        if not age_matches.empty:
            mood_matches = age_matches
        
        # Gender-based filtering
        target_gender = self.gender_var.get()
        gender_matches = mood_matches[(mood_matches["Gender"].str.contains(target_gender, case=False, na=False)) | (mood_matches["Gender"] == "All")]
        if not gender_matches.empty:
            mood_matches = gender_matches

        # Then filter by energy level if possible (handle both string and int levels)
        level_map = {"LOW": "Low", "MEDIUM": "Normal", "HIGH": "High", 1: "Low", 2: "Normal", 3: "High"}
        energy_level = level_map.get(str(level).upper(), "Normal") if isinstance(level, (str, int)) else "Normal"
        potential_res = mood_matches[mood_matches["Energy_Level"].str.contains(energy_level, case=False, na=False)]
        
        # Randomize results
        rec_count = APP_SETTINGS.get("rec_count", 5)
        if not potential_res.empty:
            res = potential_res.sample(frac=1).head(rec_count)
        else:
            res = mood_matches.sample(frac=1).head(rec_count)
        
        # Record History
        u = self.controller.current_user
        if u:
            game_names = res["Game_Name"].tolist() if not res.empty else []
            record_history(u['email'], "Quick Scan", m, f"Intensity: {level}, Age: {target_age_group}", games=game_names)
        
        self.controller.show_frame("ResultScreen", mood=f"{m} ({target_age_group})", games_df=res)

class MoodTestScreen(tk.Frame):
    def __init__(self, parent, controller):
        super().__init__(parent, bg="#000000")
        self.controller = controller
        
        # Sidebar removed per user request for full cinematic view
        # Sidebar(self, controller) 
        
        self.canv = tk.Canvas(self, bg="#000000", highlightthickness=0)
        self.sb = tk.Scrollbar(self, orient="vertical", command=self.canv.yview)
        self.canv.configure(yscrollcommand=self.on_scroll)
        
        self.sb.pack(side="right", fill="y")
        self.canv.pack(side="left", fill="both", expand=True)
        
        self.raw_bg = None
        self.bind("<Configure>", self.on_resize)
        self.canv.bind_all("<MouseWheel>", lambda e: self.canv.yview_scroll(int(-1*(e.delta/120)), "units"))
        self.load_background()

    def on_scroll(self, first, last):
        self.sb.set(first, last)
        if hasattr(self, "bg_photo") and self.bg_photo:
            w, h = self.winfo_width(), self.winfo_height()
            self.canv.coords("bg", self.canv.canvasx(w/2), self.canv.canvasy(h/2))

    def load_background(self):
        try:
            if MOOD_TEST_BG_PATH.exists():
                self.raw_bg = Image.open(MOOD_TEST_BG_PATH)
                self.update_bg()
            else: self.render_content()
        except: self.render_content()

    def update_bg(self):
        w, h = self.winfo_width(), self.winfo_height()
        if w > 1 and h > 1:
            self.canv.delete("bg")
            if self.raw_bg:
                iw, ih = self.raw_bg.size
                ratio = max(w/iw, h/ih)
                nw, nh = int(iw * ratio), int(ih * ratio)
                img = self.raw_bg.resize((nw, nh), Image.Resampling.LANCZOS)
                img = ImageEnhance.Brightness(img).enhance(0.2)
                self.bg_photo = ImageTk.PhotoImage(img)
                self.canv.create_image(w/2, h/2, image=self.bg_photo, anchor="center", tags="bg")
            self.render_content()

    def on_resize(self, e): self.update_bg()

    def render_content(self):
        self.canv.delete("content")
        w, h = self.winfo_width(), self.winfo_height()
        
        # Header (Direct Canvas Placement for True Transparency)
        # Brain Logo
        self.canv.create_text(w/2, 60, text="🧠", font=("Segoe UI Symbol", 42), fill="#ff3b3b", tags="content")
        
        # "NEURAL ANALYSIS" Title
        self.canv.create_text(w/2, 120, text="NEURAL ", font=("Impact", 42), fill="white", anchor="e", tags="content")
        self.canv.create_text(w/2, 120, text="ANALYSIS", font=("Impact", 42), fill="#ff3b3b", anchor="w", tags="content")
        
        # Subtitle
        self.canv.create_text(w/2, 175, text="Answer these 6 simple questions to find games that match your current profile.", 
                              font=("Segoe UI", 11), fill="#aaa", tags="content")

        # Top Right Back Link
        back_tag = "top_back_link"
        self.canv.create_text(w - 60, 50, text="← BACK TO HUB", fill="#888", font=("Segoe UI", 11, "bold"), anchor="ne", tags=("content", back_tag))
        self.canv.tag_bind(back_tag, "<Button-1>", lambda e: self.controller.show_frame("HomeScreen"))
        self.canv.tag_bind(back_tag, "<Enter>", lambda e: [self.canv.itemconfig(back_tag, fill="#ff3b3b"), self.canv.config(cursor="hand2")])
        self.canv.tag_bind(back_tag, "<Leave>", lambda e: [self.canv.itemconfig(back_tag, fill="#888"), self.canv.config(cursor="")])

        self.vars = {k: tk.IntVar(value=2) for k in ["energy", "stress", "current_mood", "social", "focus", "time"]}
        
        # Determine default age group index for the 7th factor
        age_map = {"Kids": 0, "Teen": 1, "Young Adult": 2, "Adult": 3}
        default_age_idx = age_map.get(self.controller.current_user.get("age_group", "Adult"), 2)
        self.vars["age_factor"] = tk.IntVar(value=default_age_idx)
        
        self.gender_var = tk.StringVar(value=self.controller.current_user.get("gender", "Male"))
        
        qs = [
            ("Neural Identity", "age_factor", "#ff3b3b", [("Kids", "👶", 0), ("Teen", "🎒", 1), ("Young Adult", "🎓", 2), ("Adult", "👔", 3)]),
            ("Gender Identity", "gender", "#3b82f6", [("Male", "👨", "Male"), ("Female", "👩", "Female"), ("Other", "🌈", "Other")]),
            ("Energy Level", "energy", "#3b82f6", [("Low", "🔋", 1), ("Normal", "⚡", 2), ("High", "🔥", 3)]),
            ("Stress Level", "stress", "#ff3b3b", [("Low", "🧘", 1), ("Normal", "⚖️", 2), ("High", "🤯", 3)]),
            ("Current Mood", "current_mood", "#8b5cf6", [("Sad", "😢", 1), ("Neutral", "😐", 2), ("Happy", "😊", 3)]),
            ("Social Setting", "social", "#ec4899", [("Alone", "👤", 1), ("Small Group", "👥", 2), ("Party", "🎉", 3)]),
            ("Focus Level", "focus", "#10b981", [("Relaxed", "🌊", 1), ("Focused", "🎯", 2), ("Intense", "⚡", 3)]),
            ("Available Time", "time", "#f59e0b", [("Quick", "⏱️", 1), ("Standard", "⌛", 2), ("Long", "♾️", 3)])
        ]
        
        # We'll place items floating on the canvas
        card_w, card_h = 500, 220
        start_y = 230
        for i, (title, key, color, options) in enumerate(qs):
            col = i % 2
            row = i // 2
            
            # Centering calculation
            x = (w/2 - 20) if col == 0 else (w/2 + 20)
            y = start_y + row * (card_h + 40)
            
            anchor = "ne" if col == 0 else "nw"
            title_x = x - card_w/2 if col == 0 else x + card_w/2
            
            # Section Title (Floating)
            self.canv.create_text(title_x, y, text=title.upper(), font=("Impact", 20), fill="white", tags="content")
            
            # Selector Container (Minimal)
            container = tk.Frame(self.canv, bg="#000000", highlightthickness=0)
            
            if key == "gender":
                ChoiceSelector(container, self.gender_var, options, color=color).pack(fill="x", expand=True)
            else:
                ChoiceSelector(container, self.vars[key], options, color=color).pack(fill="x", expand=True)
            
            self.canv.create_window(title_x, y + 45, window=container, anchor="n", width=card_w, tags="content")

        # CTA Button Area
        footer = tk.Frame(self.canv, bg="#000000", pady=20)
        PremiumButton(footer, "FIND GAMES →", self.predict, width=350, height=60, color="#ff3b3b").pack()
        
        footer_y = start_y + 4 * (card_h + 40) + 20
        self.canv.create_window(w/2, footer_y, window=footer, anchor="n", tags="content")
        
        # Final scrollregion update
        self.canv.configure(scrollregion=(0, 0, w, footer_y + 150))

    def predict(self):
        if GAMES_DATA.empty:
            messagebox.showerror("Database Error", "Neural game records not available.")
            return
        
        # Show loading screen
        self.controller.show_frame("LoadingScreen")
        
        # Set callback to process when loading completes
        self.controller.current_frame.set_on_complete(self._process_prediction)
    
    def _process_prediction(self):
        v = [self.vars[k].get() for k in ["energy", "stress", "current_mood", "social", "focus", "time"]]
        if ML_MODEL is not None:
            try:
                m = ML_MODEL.predict([v])[0]
                res = GAMES_DATA[GAMES_DATA["Mood"].str.contains(m, case=False, na=False)]
                
                # Age-based filtering (Using the 7th Neural Factor)
                age_idx = self.vars["age_factor"].get()
                target_age_group = ["Kids", "Teen", "Young Adult", "Adult"][age_idx]
                
                age_res = res[res["Age_Group"].str.contains(target_age_group, case=False, na=False)]
                if not age_res.empty:
                    res = age_res
                
                # Gender-based filtering
                target_gender = self.gender_var.get()
                gender_res = res[(res["Gender"].str.contains(target_gender, case=False, na=False)) | (res["Gender"] == "All")]
                if not gender_res.empty:
                    res = gender_res

                # Randomize and take top 5
                rec_count = APP_SETTINGS.get("rec_count", 5)
                res = res.sample(frac=1).head(rec_count)
                
                # Record History
                u = self.controller.current_user
                if u:
                    game_names = res["Game_Name"].tolist() if not res.empty else []
                    record_history(u['email'], "Mood Test", m, f"Energy:{v[0]}, Stress:{v[1]}, AgeFactor:{target_age_group}", games=game_names)
                
                self.controller.show_frame("ResultScreen", mood=f"{m} ({target_age_group})", games_df=res)
            except Exception as e:
                messagebox.showerror("Inference Error", f"Failed to process neural data: {e}")
        else: messagebox.showerror("Core Error", "ML Model not loaded.")

class AIAssistantScreen(tk.Frame):
    def __init__(self, parent, controller):
        super().__init__(parent, bg="#000000")
        self.controller = controller
        Sidebar(self, controller)
        
        self.canv = tk.Canvas(self, bg="#000000", highlightthickness=0)
        self.sb = tk.Scrollbar(self, orient="vertical", command=self.canv.yview)
        self.canv.configure(yscrollcommand=self.on_scroll)
        
        self.sb.pack(side="right", fill="y")
        self.canv.pack(side="left", fill="both", expand=True)
        
        self.raw_bg = None
        self.bind("<Configure>", self.on_resize)
        self.canv.bind_all("<MouseWheel>", lambda e: self.canv.yview_scroll(int(-1*(e.delta/120)), "units"))
        self.load_background()

    def on_scroll(self, first, last):
        self.sb.set(first, last)
        if hasattr(self, "bg_photo") and self.bg_photo:
            self.canv.coords("bg", self.canv.canvasx(0), self.canv.canvasy(0))

    def load_background(self):
        try:
            if AI_CHAT_BG_PATH.exists():
                self.raw_bg = Image.open(AI_CHAT_BG_PATH)
                self.update_bg()
            else: self.render_content()
        except: self.render_content()

    def update_bg(self):
        w, h = self.winfo_width(), self.winfo_height()
        if w > 1 and h > 1:
            self.canv.delete("bg")
            if self.raw_bg:
                img = self.raw_bg.resize((w, h), Image.Resampling.LANCZOS)
                img = ImageEnhance.Brightness(img).enhance(0.2)
                self.bg_photo = ImageTk.PhotoImage(img)
                self.canv.create_image(0, 0, image=self.bg_photo, anchor="nw", tags="bg")
            self.render_content()

    def on_resize(self, e): self.update_bg()

    def render_content(self):
        self.canv.delete("content")
        w, h = self.winfo_width(), self.winfo_height()
        if w < 10: return

        # --- Header (Direct Canvas Text for 100% Transparency) ---
        self.canv.create_text(w/2, 60, text="NEURAL CHAT", 
                               fill=COLORS["primary"], font=("Impact", 48), anchor="n", tags="content")
        self.canv.create_text(w/2, 140, text="Describe your current state in plain English for a semantic recommendation.", 
                               fill="#ccc", font=("Segoe UI", 12), justify="center", width=800, anchor="n", tags="content")

        # Top Right Back Link
        back_tag = "top_back_link"
        self.canv.create_text(w - 60, 50, text="← BACK TO HUB", fill="#888", font=("Segoe UI", 11, "bold"), anchor="ne", tags=("content", back_tag))
        self.canv.tag_bind(back_tag, "<Button-1>", lambda e: self.controller.show_frame("HomeScreen"))
        self.canv.tag_bind(back_tag, "<Enter>", lambda e: [self.canv.itemconfig(back_tag, fill=COLORS["primary"]), self.canv.config(cursor="hand2")])
        self.canv.tag_bind(back_tag, "<Leave>", lambda e: [self.canv.itemconfig(back_tag, fill="#888"), self.canv.config(cursor="")])

        # --- Main Input Card (Minimalist) ---
        input_w = min(w - 120, 900)
        # Use a single minimal container with thin border
        input_f = tk.Frame(self.canv, bg="#050505", padx=2, pady=2, highlightthickness=1, highlightbackground="#333")
        
        self.txt = tk.Text(input_f, height=6, bg="#080808", fg="#fff", 
                           font=("Consolas", 14), relief="flat", padx=25, pady=25, 
                           insertbackground="#fff", highlightthickness=0)
        self.txt.pack(fill="both", expand=True)
        
        placeholder = "Describe your mood, surroundings, or what you want to achieve..."
        self.txt.insert("1.0", placeholder)
        def on_focus_in(e):
            if self.txt.get("1.0", "end-1c").strip() == placeholder:
                self.txt.delete("1.0", "end")
        self.txt.bind("<FocusIn>", on_focus_in)

        self.canv.create_window(w/2, 220, window=input_f, anchor="n", width=input_w, tags="content")

        # --- Neural Samples Label ---
        self.canv.create_text(w/2, 440, text="NEURAL SAMPLES", 
                               fill="#ff3b3b", font=("Segoe UI", 10, "bold"), anchor="n", tags="content")

        # --- Samples (Floating Style) ---
        samples_data = [("Stressed and tired", "🔋"), ("Ready for adventure!", "⚔️"), ("Bored at home", "🏠"), ("Competitive and sharp", "🎯")]
        
        sw = 220 # Sample width
        total_sw = len(samples_data) * (sw + 20)
        start_sx = w/2 - total_sw/2 + sw/2
        
        for i, (text, icon) in enumerate(samples_data):
            sx = start_sx + i * (sw + 20)
            tag = f"sample_{i}"
            
            # Hitbox
            hitbox = self.canv.create_rectangle(sx - sw/2, 470, sx + sw/2, 570, fill="", outline="", tags=("content", tag))
            
            # Icon
            icon_id = self.canv.create_text(sx, 505, text=icon, font=("Segoe UI Symbol", 28), fill="#ff3b3b", tags=("content", tag))
            
            # Text
            text_id = self.canv.create_text(sx, 545, text=text, font=("Segoe UI", 9, "bold"), fill="white", tags=("content", tag))
            
            def make_hover(t=tag, iid=icon_id, tid=text_id):
                def on_enter(e):
                    self.canv.itemconfig(iid, font=("Segoe UI Symbol", 34))
                    self.canv.itemconfig(tid, fill="#ff3b3b")
                def on_leave(e):
                    self.canv.itemconfig(iid, font=("Segoe UI Symbol", 28))
                    self.canv.itemconfig(tid, fill="white")
                return on_enter, on_leave
                
            def make_click(t_val=text):
                def on_click(e):
                    self.txt.delete("1.0", "end")
                    self.txt.insert("1.0", t_val)
                return on_click

            enter_cb, leave_cb = make_hover()
            self.canv.tag_bind(tag, "<Enter>", enter_cb)
            self.canv.tag_bind(tag, "<Leave>", leave_cb)
            self.canv.tag_bind(tag, "<Button-1>", make_click())

        # --- Footer Buttons ---
        footer_f = tk.Frame(self.canv, bg="#000000")
        PremiumButton(footer_f, "ANALYZE NEURAL STATE", self.predict, width=300).pack()
        
        self.canv.create_window(w/2, 620, window=footer_f, anchor="n", tags="content")

    def predict(self):
        if GAMES_DATA.empty:
            messagebox.showerror("Database Error", "Neural game records not available.")
            return
            
        t = self.txt.get("1.0", "end-1c").strip()
        if t and t != "Type how you're feeling right now...":
            if CHAT_MODEL and VECTORIZER:
                try:
                    tv = VECTORIZER.transform([t])
                    m = CHAT_MODEL.predict(tv)[0]
                    
                    res = GAMES_DATA[GAMES_DATA["Mood"].str.contains(m, case=False, na=False)]
                    
                    # Age-based filtering
                    u = self.controller.current_user
                    if u and "age_group" in u:
                        age_res = res[res["Age_Group"].str.contains(u["age_group"], case=False, na=False)]
                        if not age_res.empty:
                            res = age_res
                    
                    # Randomize and take top 5
                    rec_count = APP_SETTINGS.get("rec_count", 5)
                    res = res.sample(frac=1).head(rec_count)
                    
                    # Record History
                    u = self.controller.current_user
                    if u:
                        game_names = res["Game_Name"].tolist() if not res.empty else []
                        record_history(u['email'], "AI Chat", m, f"Query: {t[:50]}...", games=game_names)
                    
                    self.controller.show_frame("ResultScreen", mood=m, games_df=res)
                except Exception as e:
                    messagebox.showerror("NLP Error", f"Neural text processing failed: {e}")
            else: messagebox.showerror("Interface Error", "AI Models not initialized.")
        else: messagebox.showwarning("Input Required", "Please provide a neural input stream (text).")

# --- Utility Screens ---

class SettingsScreen(tk.Frame):
    def __init__(self, parent, controller):
        super().__init__(parent, bg="#000000")
        self.controller = controller
        Sidebar(self, controller)
        
        self.canvas = tk.Canvas(self, bg="#000000", highlightthickness=0)
        self.canvas.pack(fill="both", expand=True)
        
        self.raw_bg = None
        self.bind("<Configure>", self.on_resize)
        self.load_background()

    def load_background(self):
        try:
            if DASHBOARD_BG_PATH.exists():
                self.raw_bg = Image.open(DASHBOARD_BG_PATH)
                self.update_bg()
            else:
                self.render_content()
        except:
            self.render_content()

    def update_bg(self):
        w, h = self.winfo_width(), self.winfo_height()
        if w > 1 and h > 1:
            self.canvas.delete("bg")
            if self.raw_bg:
                img = self.raw_bg.resize((w, h), Image.Resampling.LANCZOS)
                img = ImageEnhance.Brightness(img).enhance(0.15)
                self.bg_photo = ImageTk.PhotoImage(img)
                self.canvas.create_image(0, 0, image=self.bg_photo, anchor="nw", tags="bg")
            self.render_content()

    def on_resize(self, e):
        self.update_bg()

    def logout(self):
        self.controller.current_user = None
        self.controller.show_frame("LoginScreen")

    def toggle_history(self):
        APP_SETTINGS["store_history"] = not APP_SETTINGS.get("store_history", True)
        save_settings()
        self.render_content()

    def set_rec_count(self, count):
        APP_SETTINGS["rec_count"] = count
        save_settings()
        self.render_content()

    def render_content(self):
        self.canvas.delete("content")
        w, h = self.winfo_width(), self.winfo_height()
        if w < 10: return

        # Header Title & Subtitle
        self.canvas.create_text(w/2, 60, text="SETTINGS PANEL", font=("Impact", 48), fill="#cc0000", tags="content")
        self.canvas.create_text(w/2, 120, text="Configure your neural identity, logging, and recommendation parameters.", 
                                font=("Segoe UI", 12), fill="#888", tags="content")

        # Get current user info
        u = self.controller.current_user or {"name": "Unknown", "email": "N/A", "role": "user", "age_group": "N/A"}

        # --- LEFT CARD: NEURAL IDENTITY ---
        left_card = tk.Frame(self.canvas, bg="#0a0a0a", padx=30, pady=25, highlightthickness=1, highlightbackground=COLORS["card_border"])
        
        tk.Label(left_card, text="NEURAL IDENTITY", fg=COLORS["primary"], bg="#0a0a0a", font=("Impact", 20)).pack(anchor="w", pady=(10, 20))
        
        details_f = tk.Frame(left_card, bg="#0a0a0a")
        details_f.pack(fill="x", pady=(0, 20))
        
        tk.Label(details_f, text=f"NAME: {u.get('name','').upper()}", fg="#fff", bg="#0a0a0a", font=("Segoe UI", 11, "bold")).pack(anchor="w", pady=5)
        tk.Label(details_f, text=f"EMAIL: {u.get('email','')}", fg="#aaa", bg="#0a0a0a", font=("Segoe UI", 11)).pack(anchor="w", pady=5)
        tk.Label(details_f, text=f"CLEARANCE: {u.get('role','user').upper()}", fg=COLORS["primary"], bg="#0a0a0a", font=("Segoe UI", 11, "bold")).pack(anchor="w", pady=5)
        tk.Label(details_f, text=f"AGE GROUP: {u.get('age_group','N/A').upper()}", fg="#aaa", bg="#0a0a0a", font=("Segoe UI", 11)).pack(anchor="w", pady=5)
        
        btn_f1 = tk.Frame(left_card, bg="#0a0a0a")
        btn_f1.pack(fill="x", pady=(20, 0))
        
        b1 = PremiumButton(btn_f1, "EDIT IDENTITY", lambda: self.controller.show_frame("EditProfileScreen"), width=190, height=44, color="#cc0000")
        b1.pack(side="left", padx=(0, 20))
        b2 = PremiumButton(btn_f1, "DISCONNECT", self.logout, width=190, height=44, color="#222")
        b2.pack(side="left")

        # --- RIGHT CARD: PREFERENCES ---
        right_card = tk.Frame(self.canvas, bg="#0a0a0a", padx=30, pady=25, highlightthickness=1, highlightbackground=COLORS["card_border"])
        
        tk.Label(right_card, text="SYSTEM PREFERENCES", fg=COLORS["primary"], bg="#0a0a0a", font=("Impact", 20)).pack(anchor="w", pady=(10, 15))
        
        # Telemetry
        is_logging = APP_SETTINGS.get('store_history', True)
        log_status_text = "ACTIVE" if is_logging else "DISABLED"
        log_color = COLORS["success"] if is_logging else "#888"
        
        tel_f = tk.Frame(right_card, bg="#0a0a0a")
        tel_f.pack(fill="x", pady=(0, 8))
        tk.Label(tel_f, text="DATA LOGGING: ", fg="#aaa", bg="#0a0a0a", font=("Segoe UI", 10, "bold")).pack(side="left")
        tk.Label(tel_f, text=log_status_text, fg=log_color, bg="#0a0a0a", font=("Segoe UI", 10, "bold")).pack(side="left")
        
        tel_btn_f = tk.Frame(right_card, bg="#0a0a0a")
        tel_btn_f.pack(fill="x", pady=(0, 15))
        b3 = PremiumButton(tel_btn_f, "TOGGLE LOGGING", self.toggle_history, width=190, height=40, color="#222")
        b3.pack(side="left")
        
        # Capacity
        current_count = APP_SETTINGS.get('rec_count', 5)
        cap_f = tk.Frame(right_card, bg="#0a0a0a")
        cap_f.pack(fill="x", pady=(0, 8))
        tk.Label(cap_f, text="RECOMMENDATION CAPACITY:", fg="#aaa", bg="#0a0a0a", font=("Segoe UI", 10, "bold")).pack(anchor="w")
        
        cap_btn_f = tk.Frame(right_card, bg="#0a0a0a")
        cap_btn_f.pack(fill="x", pady=(0, 20))
        for val in [3, 5, 10]:
            is_active = (current_count == val)
            btn_color = "#cc0000" if is_active else "#222"
            cb = PremiumButton(cap_btn_f, f"{val} GAMES", lambda v=val: self.set_rec_count(v), width=120, height=40, color=btn_color)
            cb.pack(side="left", padx=(0, 10))

        # View History button
        hist_btn_f = tk.Frame(right_card, bg="#0a0a0a")
        hist_btn_f.pack(fill="x", pady=(5, 0))
        b4 = PremiumButton(hist_btn_f, "VIEW HISTORY LOGS", lambda: self.controller.show_frame("HistoryScreen"), width=400, height=44, color="#cc0000")
        b4.pack(fill="x")

        # Place the two cards on the canvas centered symmetrically with a 40px gap
        card_y = 180
        self.canvas.create_window(w/2 - 20, card_y, window=left_card, width=460, height=380, anchor="ne", tags="content")
        self.canvas.create_window(w/2 + 20, card_y, window=right_card, width=460, height=380, anchor="nw", tags="content")

        # Bottom Back Link
        back_tag = "back_link"
        self.canvas.create_text(w/2, h - 60, text="← BACK TO HUB", fill="#444", font=("Segoe UI", 11, "bold"), tags=("content", back_tag))
        self.canvas.tag_bind(back_tag, "<Button-1>", lambda e: self.controller.show_frame("HomeScreen"))
        self.canvas.tag_bind(back_tag, "<Enter>", lambda e: [self.canvas.itemconfig(back_tag, fill="#cc0000"), self.canvas.config(cursor="hand2")])
        self.canvas.tag_bind(back_tag, "<Leave>", lambda e: [self.canvas.itemconfig(back_tag, fill="#444"), self.canvas.config(cursor="")])

class ProfileScreen(tk.Frame):
    def __init__(self, parent, controller):
        super().__init__(parent, bg="#000000")
        self.controller = controller
        Sidebar(self, controller)
        
        self.canvas = tk.Canvas(self, bg="#000000", highlightthickness=0)
        self.canvas.pack(side="left", fill="both", expand=True)
        
        self.raw_bg = None
        self.canvas.bind("<Configure>", self.on_resize)
        self.load_background()

    def load_background(self):
        try:
            if DASHBOARD_BG_PATH.exists():
                self.raw_bg = Image.open(DASHBOARD_BG_PATH)
                self.update_bg()
            else: self.render_content()
        except: self.render_content()

    def update_bg(self):
        w, h = self.canvas.winfo_width(), self.canvas.winfo_height()
        if w > 1 and h > 1:
            if self.raw_bg:
                img = self.raw_bg.resize((w, h), Image.Resampling.LANCZOS)
                img = ImageEnhance.Brightness(img).enhance(0.15)
                self.bg_photo = ImageTk.PhotoImage(img)
                self.canvas.create_image(0, 0, image=self.bg_photo, anchor="nw")
            self.render_content()

    def on_resize(self, e): self.update_bg()

    def render_content(self):
        self.canvas.delete("content")
        w, h = self.canvas.winfo_width(), self.canvas.winfo_height()
        u = self.controller.current_user or {}
        
        # Identity Header
        self.canvas.create_text(w/2, h/2 - 150, text="NEURAL IDENTITY", fill="#cc0000", font=("Impact", 42), tags="content")
        
        # User Info
        y = h/2 - 50
        self.canvas.create_text(w/2, y, text=u.get('name', 'UNKNOWN').upper(), fill="#fff", font=("Impact", 32), tags="content")
        
        y += 50
        details = f"{u.get('age_group', 'Neural Entity')} | {u.get('gender', 'Hybrid')} Identity | Access Level: {u.get('role', 'User').upper()}"
        self.canvas.create_text(w/2, y, text=details, fill="#888", font=("Segoe UI", 12, "bold"), tags="content")
        
        # Actions
        y += 100
        edit_btn = PremiumButton(self.canvas, "EDIT IDENTITY", lambda: self.controller.show_frame("EditProfileScreen"), width=280, color="#cc0000")
        self.canvas.create_window(w/2, y, window=edit_btn, tags="content")
        
        y += 60
        def logout():
            self.controller.current_user = None
            self.controller.show_frame("LoginScreen")
        logout_btn = PremiumButton(self.canvas, "TERMINAL DISCONNECT", logout, width=280, color="#b91c1c")
        self.canvas.create_window(w/2, y, window=logout_btn, tags="content")
        
        y += 60
        back_tag = "back_hub"
        self.canvas.create_text(w/2, y, text="← BACK TO HUB", fill="#444", font=("Segoe UI", 11, "bold"), tags=("content", back_tag))
        self.canvas.tag_bind(back_tag, "<Button-1>", lambda e: self.controller.show_frame("HomeScreen"))
        self.canvas.tag_bind(back_tag, "<Enter>", lambda e: self.canvas.itemconfig(back_tag, fill="#cc0000"))
        self.canvas.tag_bind(back_tag, "<Leave>", lambda e: self.canvas.itemconfig(back_tag, fill="#444"))

class EditProfileScreen(tk.Frame):
    def __init__(self, parent, controller):
        super().__init__(parent, bg="#000000")
        self.controller = controller
        Sidebar(self, controller)
        
        self.canvas = tk.Canvas(self, bg="#000000", highlightthickness=0)
        self.canvas.pack(side="left", fill="both", expand=True)
        
        self.raw_bg = None
        self.bind("<Configure>", self.on_resize)
        self.load_background()

    def load_background(self):
        try:
            if DASHBOARD_BG_PATH.exists():
                self.raw_bg = Image.open(DASHBOARD_BG_PATH)
                self.update_bg()
            else: self.render_content()
        except: self.render_content()

    def update_bg(self):
        w, h = self.winfo_width(), self.winfo_height()
        if w > 1 and h > 1:
            if self.raw_bg:
                img = self.raw_bg.resize((w, h), Image.Resampling.LANCZOS)
                img = ImageEnhance.Brightness(img).enhance(0.15)
                self.bg_photo = ImageTk.PhotoImage(img)
                self.canvas.create_image(0, 0, image=self.bg_photo, anchor="nw")
            self.render_content()

    def on_resize(self, e): self.update_bg()

    def render_content(self):
        self.canvas.delete("content")
        w, h = self.winfo_width(), self.winfo_height()
        u = self.controller.current_user or {}
        
        self.canvas.create_text(w/2, h/2 - 200, text="EDIT IDENTITY", fill="#cc0000", font=("Impact", 36), tags="content")
        
        input_w = 320
        y = h/2 - 100
        self.name = PremiumEntry(self.canvas, "Display Name", initial=u.get("name", ""))
        self.canvas.create_window(w/2, y, window=self.name, width=input_w, tags="content")
        
        y += 80
        self.age = PremiumEntry(self.canvas, "Age", initial=str(u.get("age", "")))
        self.canvas.create_window(w/2, y, window=self.age, width=input_w, tags="content")
        
        y += 60
        self.canvas.create_text(w/2 - input_w/2, y, text="GENDER IDENTITY", fill=COLORS["primary"], font=("Segoe UI", 9, "bold"), anchor="w", tags="content")
        
        y += 45
        self.gender_var = tk.StringVar(value=u.get("gender", "Male"))
        self.gender_selector = ChoiceSelector(self.canvas, self.gender_var, [("Male", "👨", "Male"), ("Female", "👩", "Female"), ("Other", "🌈", "Other")])
        self.canvas.create_window(w/2, y, window=self.gender_selector, width=input_w, tags="content")
        
        y += 100
        save_btn = PremiumButton(self.canvas, "SAVE CHANGES", self.save, width=280, color="#cc0000")
        self.canvas.create_window(w/2, y, window=save_btn, tags="content")
        
        y += 60
        cancel_tag = "cancel_btn"
        self.canvas.create_text(w/2, y, text="CANCEL", fill="#666", font=("Segoe UI", 11, "bold"), tags=("content", cancel_tag))
        self.canvas.tag_bind(cancel_tag, "<Button-1>", lambda e: self.controller.show_frame("ProfileScreen"))
        self.canvas.tag_bind(cancel_tag, "<Enter>", lambda e: self.canvas.itemconfig(cancel_tag, fill="#fff"))
        self.canvas.tag_bind(cancel_tag, "<Leave>", lambda e: self.canvas.itemconfig(cancel_tag, fill="#666"))

    def save(self):
        u = self.controller.current_user
        if not u: return
        
        new_name = self.name.get().strip()
        new_age_str = self.age.get().strip()
        new_gender = self.gender_var.get()
        
        if not (new_name and new_age_str):
            messagebox.showwarning("Neural Error", "Incomplete identity data stream.")
            return
            
        try:
            new_age = int(new_age_str)
            # Determine Age Group
            if new_age < 13: age_group = "Kids"
            elif new_age < 18: age_group = "Teen"
            elif new_age < 26: age_group = "Young Adult"
            else: age_group = "Adult"
        except:
            messagebox.showerror("Format Error", "Age must be a numeric integer.")
            return
            
        users = load_users()
        for user in users:
            if user['email'] == u['email']:
                user['name'] = new_name
                user['age'] = new_age
                user['age_group'] = age_group
                user['gender'] = new_gender
                # Update current session
                self.controller.current_user = user
                break
                
        save_users(users)
        messagebox.showinfo("Identity Sync", "Neural profile updated successfully.")
        self.controller.show_frame("ProfileScreen")

class AboutScreen(tk.Frame):
    def __init__(self, parent, controller):
        super().__init__(parent, bg=COLORS["bg"])
        self.controller = controller
        
        self.canvas = tk.Canvas(self, bg=COLORS["bg"], highlightthickness=0)
        self.canvas.pack(fill="both", expand=True)
        
        self.raw_bg = None
        self.bind("<Configure>", self.on_resize)
        self.load_background()

    def load_background(self):
        try:
            if LOGIN_BG_PATH.exists():
                self.raw_bg = Image.open(LOGIN_BG_PATH)
                self.update_bg()
            else:
                self.render_content()
        except:
            self.render_content()

    def update_bg(self):
        w, h = self.winfo_width(), self.winfo_height()
        if w > 1 and h > 1:
            if self.raw_bg:
                img = self.raw_bg.resize((w, h), Image.Resampling.LANCZOS)
                img = ImageEnhance.Brightness(img).enhance(0.18)
                self.bg_photo = ImageTk.PhotoImage(img)
                self.canvas.create_image(0, 0, image=self.bg_photo, anchor="nw")
            self.render_content()

    def on_resize(self, e):
        self.update_bg()

    def render_content(self):
        self.canvas.delete("overlay")
        w, h = self.winfo_width(), self.winfo_height()
        if w < 10: return
        
        # --- Back Arrow (To Landing) ---
        back_id = self.canvas.create_text(40, 40, text="←", fill=COLORS["text"], font=("Segoe UI", 32, "bold"), tags="overlay")
        self.canvas.tag_bind(back_id, "<Button-1>", lambda e: self.controller.show_frame("LandingScreen"))
        self.canvas.tag_bind(back_id, "<Enter>", lambda e: [self.canvas.itemconfig(back_id, fill=COLORS["primary"]), self.canvas.config(cursor="hand2")])
        self.canvas.tag_bind(back_id, "<Leave>", lambda e: [self.canvas.itemconfig(back_id, fill=COLORS["text"]), self.canvas.config(cursor="")])

        # --- Content Sections ---
        y_scale = h / 750.0
        wrap_w = int(min(w - 100, 950))
        
        # Main Header
        self.canvas.create_text(w/2, 45 * y_scale, text="SYSTEM CORE INFORMATION", fill="#ffffff", font=("Impact", 28), tags="overlay")
        self.canvas.create_line(w/2 - 200, 75 * y_scale, w/2 + 200, 75 * y_scale, fill=COLORS["primary"], width=2, tags="overlay")

        # Section 1: About Project
        self.canvas.create_text(w/2, 115 * y_scale, text="ABOUT THE PROJECT", fill=COLORS["primary"], font=("Impact", 20), tags="overlay")
        about_text = "MoodOutlaw is a state-of-the-art intelligent gaming companion that bridges human psychology and digital entertainment. By evaluating your real-time emotional state through machine learning and interactive text analytics, the system dynamically guides you to the most engaging and immersive game titles matching your mood."
        self.canvas.create_text(w/2, 160 * y_scale, text=about_text, fill=COLORS["text_dim"], font=("Segoe UI", 11), justify="center", width=wrap_w, tags="overlay")
        
        # Section 2: Dataset details
        self.canvas.create_text(w/2, 245 * y_scale, text="NEURAL DATASETS", fill=COLORS["accent"], font=("Impact", 20), tags="overlay")
        dataset_text = ("• game_dataset.csv : A curated gaming catalog containing genres, age groups, gender orientations, and associated mood keys.\n"
                        "• final_questionnaire_dataset.csv : Behavioral response data maps correlating psychological choices with mood states.\n"
                        "• text_mood_dataset.csv : Natural language training records mapping expressions to target emotional categories.")
        self.canvas.create_text(w/2, 300 * y_scale, text=dataset_text, fill=COLORS["text_dim"], font=("Segoe UI", 11), justify="center", width=wrap_w, tags="overlay")
        
        # Section 3: Algorithms
        self.canvas.create_text(w/2, 395 * y_scale, text="AI ALGORITHMS & ARCHITECTURE", fill=COLORS["secondary"], font=("Impact", 20), tags="overlay")
        algo_text = ("• Logistic Regression : Classifies users' multi-attribute questionnaire responses to determine the exact mood category.\n"
                     "• Multinomial Naive Bayes : Drives the AI Chat Assistant, classifying real-time conversational sentences using tokenized features.\n"
                     "• Demographic & Mood Filtering : Recommends optimal matches through age-group alignment, gender profiles, and energy levels.")
        self.canvas.create_text(w/2, 455 * y_scale, text=algo_text, fill=COLORS["text_dim"], font=("Segoe UI", 11), justify="center", width=wrap_w, tags="overlay")
        
        # Section 4: Game Modes
        self.canvas.create_text(w/2, 545 * y_scale, text="INTEGRATED GAME MODES", fill=COLORS["success"], font=("Impact", 20), tags="overlay")
        modes_text = ("• Quick Scan Mode : Allows direct mood and energy level selection for immediate game matching.\n"
                      "• Deep Mood Test : Triggers a behavioral questionnaire that runs the Logistic Regression predictor model.\n"
                      "• AI Chat Assistant : Employs Naive Bayes and CountVectorizer to translate raw text expressions into tailored suggestions.")
        self.canvas.create_text(w/2, 595 * y_scale, text=modes_text, fill=COLORS["text_dim"], font=("Segoe UI", 11), justify="center", width=wrap_w, tags="overlay")
        
        # Bottom Back Link
        back_link_id = self.canvas.create_text(w/2, h - 35, text="← Return to Home", fill=COLORS["primary"], font=("Segoe UI", 12, "bold"), tags="overlay")
        self.canvas.tag_bind(back_link_id, "<Button-1>", lambda e: self.controller.show_frame("LandingScreen"))
        self.canvas.tag_bind(back_link_id, "<Enter>", lambda e: [self.canvas.itemconfig(back_link_id, font=("Segoe UI", 12, "bold underline")), self.canvas.config(cursor="hand2")])
        self.canvas.tag_bind(back_link_id, "<Leave>", lambda e: [self.canvas.itemconfig(back_link_id, font=("Segoe UI", 12, "bold")), self.canvas.config(cursor="")])

# --- Results (Fixed Display) ---

class ResultScreen(tk.Frame):
    def __init__(self, parent, controller, mood=None, games_df=None):
        super().__init__(parent, bg="#000000")
        self.controller = controller
        self.mood = mood or "UNKNOWN"
        self.games_df = games_df
        
        self.canv = tk.Canvas(self, bg="#000000", highlightthickness=0)
        self.sb = tk.Scrollbar(self, orient="vertical", command=self.canv.yview)
        self.canv.configure(yscrollcommand=self.on_scroll)
        
        self.sb.pack(side="right", fill="y")
        self.canv.pack(side="left", fill="both", expand=True)
        
        self.raw_bg = None
        self.bind("<Configure>", self.on_resize)
        self.canv.bind_all("<MouseWheel>", lambda e: self.canv.yview_scroll(int(-1*(e.delta/120)), "units"))
        self.load_background()

    def on_scroll(self, first, last):
        self.sb.set(first, last)
        if hasattr(self, "bg_photo") and self.bg_photo:
            w, h = self.winfo_width(), self.winfo_height()
            self.canv.coords("bg", self.canv.canvasx(w/2), self.canv.canvasy(h/2))

    def load_background(self):
        try:
            if RESULTS_BG_PATH.exists():
                self.raw_bg = Image.open(RESULTS_BG_PATH)
                self.update_bg()
            else: self.render_content()
        except: self.render_content()

    def update_bg(self):
        w, h = self.winfo_width(), self.winfo_height()
        if w > 1 and h > 1:
            self.canv.delete("bg")
            if self.raw_bg:
                iw, ih = self.raw_bg.size
                ratio = max(w/iw, h/ih)
                nw, nh = int(iw * ratio), int(ih * ratio)
                img = self.raw_bg.resize((nw, nh), Image.Resampling.LANCZOS)
                img = ImageEnhance.Brightness(img).enhance(0.25)
                self.bg_photo = ImageTk.PhotoImage(img)
                self.canv.create_image(w/2, h/2, image=self.bg_photo, anchor="center", tags="bg")
            self.render_content()

    def on_resize(self, e): self.update_bg()

    def render_content(self):
        self.canv.delete("content")
        w, h = self.winfo_width(), self.winfo_height()
        if w < 10: return

        # Header
        self.canv.create_text(w/2, 60, text="NEURAL MATCHES", font=("Impact", 48), fill="#cc0000", tags="content")
        
        # Extract core mood name if it contains intensity like "Mood (Level)"
        core_mood = self.mood.split(' (')[0].strip()
        m_info = MOOD_METADATA.get(core_mood, MOOD_METADATA["Unknown"])
        
        self.canv.create_text(w/2, 120, text=f"RECOMMENDED FOR: {m_info['icon']} {self.mood.upper()}", 
                               font=("Impact", 24), fill=m_info["color"], tags="content")

        # Results area
        start_y = 180
        if self.games_df is not None and not self.games_df.empty:
            for i, (_, g) in enumerate(self.games_df.iterrows()):
                y = start_y + i * 220
                
                # Floating Matches (Card-less)
                card = tk.Frame(self.canv, bg="#000000", padx=30, pady=25, highlightthickness=0)
                
                # Game Info
                l = tk.Frame(card, bg="#0a0a0a")
                l.pack(side="left", fill="both", expand=True)
                
                tk.Label(l, text=g.get("Game_Name", "Unknown").upper(), fg="#fff", bg="#0a0a0a", font=("Impact", 20)).pack(anchor="w")
                tk.Label(l, text=f"{g.get('Genre', 'N/A')}  |  SYSTEM RATING: {g.get('Rating', 'N/A')}/5", 
                         fg="#cc0000", bg="#0a0a0a", font=("Segoe UI", 9, "bold")).pack(anchor="w", pady=(2, 8))
                
                tk.Label(l, text=g.get("Game_Description", "No description available."), 
                         fg="#bbb", bg="#0a0a0a", font=("Segoe UI", 10), wraplength=600, justify="left").pack(anchor="w")
                
                # Actions
                r = tk.Frame(card, bg="#0a0a0a")
                r.pack(side="right", padx=10)
                PremiumButton(r, "STORE ACCESS", lambda lnk=build_link(g): webbrowser.open(lnk), width=150, height=45, color="#cc0000").pack()
                
                self.canv.create_window(w/2, y, window=card, width=min(w-100, 900), height=200, anchor="n", tags="content")
            
            footer_y = start_y + len(self.games_df) * 220 + 20
        else:
            self.canv.create_text(w/2, 300, text="NO NEURAL MATCHES FOUND.", fg="#cc0000", font=("Impact", 28), tags="content")
            footer_y = 400

        # Footer Actions
        back_btn = tk.Frame(self.canv, bg="#000000")
        PremiumButton(back_btn, "← BACK TO HUB", lambda: self.controller.show_frame("HomeScreen"), width=200, height=45, color="#222").pack()
        self.canv.create_window(20, 20, window=back_btn, anchor="nw", tags="content")
        
        self.canv.configure(scrollregion=(0, 0, w, footer_y + 100))

class HistoryScreen(tk.Frame):
    def __init__(self, parent, controller):
        super().__init__(parent, bg="#000000")
        self.controller = controller
        Sidebar(self, controller)
        
        self.canv = tk.Canvas(self, bg="#000000", highlightthickness=0)
        self.sb = tk.Scrollbar(self, orient="vertical", command=self.canv.yview)
        self.canv.configure(yscrollcommand=self.on_scroll)
        
        self.sb.pack(side="right", fill="y")
        self.canv.pack(side="left", fill="both", expand=True)
        
        self.raw_bg = None
        self.bind("<Configure>", self.on_resize)
        self.canv.bind_all("<MouseWheel>", lambda e: self.canv.yview_scroll(int(-1*(e.delta/120)), "units"))
        self.load_background()

    def on_scroll(self, first, last):
        self.sb.set(first, last)
        if hasattr(self, "bg_photo") and self.bg_photo:
            self.canv.coords("bg", self.canv.canvasx(0), self.canv.canvasy(0))

    def load_background(self):
        try:
            if DASHBOARD_BG_PATH.exists():
                self.raw_bg = Image.open(DASHBOARD_BG_PATH)
                self.update_bg()
            else: self.render_content()
        except: self.render_content()

    def update_bg(self):
        w, h = self.winfo_width(), self.winfo_height()
        if w > 1 and h > 1:
            self.canv.delete("bg")
            if self.raw_bg:
                img = self.raw_bg.resize((w, h), Image.Resampling.LANCZOS)
                img = ImageEnhance.Brightness(img).enhance(0.2)
                self.bg_photo = ImageTk.PhotoImage(img)
                self.canv.create_image(0, 0, image=self.bg_photo, anchor="nw", tags="bg")
            self.render_content()

    def on_resize(self, e): self.update_bg()

    def render_content(self):
        self.canv.delete("content")
        w, h = self.winfo_width(), self.winfo_height()
        if w < 10: return

        # Top-Left Back Link
        back_tag = "top_back_link"
        self.canv.create_text(50, 40, text="← BACK TO HUB", fill="#cc0000", font=("Segoe UI", 11, "bold"), anchor="w", tags=("content", back_tag))
        self.canv.tag_bind(back_tag, "<Button-1>", lambda e: self.controller.show_frame("HomeScreen"))
        self.canv.tag_bind(back_tag, "<Enter>", lambda e: [self.canv.itemconfig(back_tag, fill="#ff3b3b"), self.canv.config(cursor="hand2")])
        self.canv.tag_bind(back_tag, "<Leave>", lambda e: [self.canv.itemconfig(back_tag, fill="#cc0000"), self.canv.config(cursor="")])

        # Header
        self.canv.create_text(w/2, 60, text="NEURAL HISTORY", font=("Impact", 48), fill="#cc0000", tags="content")
        self.canv.create_text(w/2, 120, text="Your past moods and AI-driven recommendations.", 
                               font=("Segoe UI", 12), fill="#999", tags="content")

        u = self.controller.current_user
        if not u: return
        
        history = [entry for entry in reversed(load_history()) if entry.get('email') == u['email']]
        
        start_y = 180
        if history:
            for i, entry in enumerate(history):
                y = start_y + i * 220
                
                card = tk.Frame(self.canv, bg="#000000", padx=30, pady=20, highlightthickness=0)
                
                # Left Side: Info
                l = tk.Frame(card, bg="#0a0a0a")
                l.pack(side="left", fill="both", expand=True)
                
                tk.Label(l, text=f"{entry.get('timestamp', 'N/A')}", fg="#666", bg="#0a0a0a", font=("Segoe UI", 9)).pack(anchor="w")
                tk.Label(l, text=f"MOOD: {entry.get('mood', 'N/A').upper()}", fg="#fff", bg="#0a0a0a", font=("Impact", 20)).pack(anchor="w", pady=(2, 5))
                tk.Label(l, text=f"TYPE: {entry.get('type', 'N/A')}", fg="#cc0000", bg="#0a0a0a", font=("Segoe UI", 9, "bold")).pack(anchor="w")
                
                if entry.get('details'):
                    tk.Label(l, text=f"DETAILS: {entry['details']}", fg="#888", bg="#0a0a0a", font=("Segoe UI", 9, "italic")).pack(anchor="w", pady=(5, 0))
                
                # Right Side: Recommended Games
                r = tk.Frame(card, bg="#0a0a0a", padx=20)
                r.pack(side="right", fill="y")
                
                tk.Label(r, text="RECOMMENDED GAMES", fg="#cc0000", bg="#0a0a0a", font=("Segoe UI", 8, "bold")).pack(anchor="e")
                
                games = entry.get('games', [])
                if games:
                    for g in games[:3]: # Show top 3
                        tk.Label(r, text=f"• {g}", fg="#bbb", bg="#0a0a0a", font=("Segoe UI", 10)).pack(anchor="e")
                    if len(games) > 3:
                        tk.Label(r, text=f"+ {len(games)-3} more", fg="#555", bg="#0a0a0a", font=("Segoe UI", 9)).pack(anchor="e")
                else:
                    tk.Label(r, text="None recorded", fg="#444", bg="#0a0a0a", font=("Segoe UI", 9)).pack(anchor="e")
                
                self.canv.create_window(w/2, y, window=card, width=min(w-150, 950), height=180, anchor="n", tags="content")
            
            footer_y = start_y + len(history) * 220 + 20
        else:
            self.canv.create_text(w/2, 300, text="NO NEURAL RECORDS FOUND.", fg="#cc0000", font=("Impact", 28), tags="content")
            footer_y = 400

        # Footer Actions
        footer = tk.Frame(self.canv, bg="#000000")
        PremiumButton(footer, "← BACK TO DASHBOARD", lambda: self.controller.show_frame("HomeScreen"), width=300, height=50, color="#222").pack()
        
        self.canv.create_window(w/2, footer_y, window=footer, anchor="n", tags="content")
        self.canv.configure(scrollregion=(0, 0, w, footer_y + 100))

class GameDetailScreen(tk.Frame):
    def __init__(self, parent, controller, game=None):
        super().__init__(parent, bg="#000000")
        self.controller = controller
        Sidebar(self, controller)
        
        self.canvas = tk.Canvas(self, bg="#000000", highlightthickness=0)
        self.canvas.pack(side="left", fill="both", expand=True)
        
        self.game = game
        self.raw_bg = None
        self.canvas.bind("<Configure>", self.on_resize)
        self.load_background()

    def load_background(self):
        try:
            # Always start with the searchresult background image
            bg_path = BASE_DIR / "assets" / "searchresult_bg.jpg"
            if not bg_path.exists():
                # Fallback chain: game-specific → results_bg → dashboard_bg
                if self.game:
                    game_name = str(self.game.get("Game_Name", "")).lower()
                    if "god of war" in game_name:
                        bg_path = BASE_DIR / "assets" / "gow.png"
                    elif "spider" in game_name:
                        bg_path = BASE_DIR / "assets" / "spiderman.png"
                    elif "assassin" in game_name:
                        bg_path = BASE_DIR / "assets" / "ac.png"
                    elif "duty" in game_name or "cod" in game_name:
                        bg_path = BASE_DIR / "assets" / "cod.png"
                    elif "red dead" in game_name or "redemption" in game_name:
                        bg_path = BASE_DIR / "assets" / "rdr2.png"
                    elif "last of us" in game_name or "tlou" in game_name:
                        bg_path = BASE_DIR / "assets" / "tlou2.png"
                    else:
                        bg_path = BASE_DIR / "assets" / "results_bg.png"
                else:
                    bg_path = BASE_DIR / "assets" / "results_bg.png"
            
            if bg_path.exists():
                self.raw_bg = Image.open(bg_path)
            elif DASHBOARD_BG_PATH.exists():
                self.raw_bg = Image.open(DASHBOARD_BG_PATH)
            
            self.update_bg()
        except Exception as e:
            print(f"Detail BG Load Error: {e}")
            self.render_content()

    def update_bg(self):
        w, h = self.canvas.winfo_width(), self.canvas.winfo_height()
        if w > 1 and h > 1:
            self.canvas.delete("bg")
            if self.raw_bg:
                img = self.raw_bg.resize((w, h), Image.Resampling.LANCZOS)
                img = ImageEnhance.Brightness(img).enhance(0.45)
                self.bg_photo = ImageTk.PhotoImage(img)
                self.canvas.create_image(0, 0, image=self.bg_photo, anchor="nw", tags="bg")
            self.render_content()

    def on_resize(self, e): self.update_bg()

    def render_content(self):
        self.canvas.delete("content")
        w, h = self.canvas.winfo_width(), self.canvas.winfo_height()
        if w < 10: return

        if self.game is None:
            self.canvas.create_text(w/2, h/2, text="NO DATA SELECTED", fill="#cc0000", font=("Impact", 32), tags="content")
            return

        # Main HUD container Frame placed inside Canvas
        hud = tk.Frame(self.canvas, bg="#050505", padx=40, pady=30, highlightthickness=1, highlightbackground="#cc0000")
        
        # Header inside HUD
        tk.Label(hud, text=str(self.game.get("Game_Name", "Unknown")).upper(), fg="#cc0000", bg="#050505", font=("Impact", 42)).pack(pady=(0, 20))
        
        # Details Grid
        details = [
            ("GENRE", self.game.get('Genre', 'N/A')),
            ("SYSTEM RATING", f"⭐ {self.game.get('Rating', 'N/A')}/5"),
            ("DEVELOPER", self.game.get('Developer', 'N/A')),
            ("RELEASE", self.game.get('Release_Year', 'N/A')),
            ("NEURAL MOOD", self.game.get('Mood', 'N/A')),
            ("PLATFORMS", self.game.get('Platform', 'N/A'))
        ]
        
        grid_f = tk.Frame(hud, bg="#050505")
        grid_f.pack(fill="x", pady=(0, 20))
        
        for i, (k, v) in enumerate(details):
            f = tk.Frame(grid_f, bg="#050505")
            f.grid(row=i//3, column=i%3, sticky="w", padx=20, pady=10)
            tk.Label(f, text=k, fg="#cc0000", bg="#050505", font=("Segoe UI", 9, "bold")).pack(anchor="w")
            tk.Label(f, text=str(v), fg="#fff", bg="#050505", font=("Segoe UI", 12)).pack(anchor="w")

        # Description
        tk.Label(hud, text="NEURAL DESCRIPTION", fg="#cc0000", bg="#050505", font=("Segoe UI", 10, "bold")).pack(anchor="w", pady=(10, 5))
        tk.Label(hud, text=str(self.game.get("Game_Description", "No data available.")), 
                 fg="#bbb", bg="#050505", font=("Segoe UI", 12), wraplength=700, justify="left").pack(anchor="w", pady=(0, 20))

        # Actions
        actions = tk.Frame(hud, bg="#050505", pady=10)
        actions.pack(fill="x", side="bottom")
        
        PremiumButton(actions, "EXTERNAL STORE ACCESS", lambda: webbrowser.open(build_link(self.game)), width=240, height=45, color="#cc0000").pack(side="left")
        PremiumButton(actions, "← BACK TO HUB", lambda: self.controller.show_frame("HomeScreen"), width=180, height=45, color="#222").pack(side="right")
        
        # Center the HUD inside the canvas
        self.canvas.create_window(w/2, h/2, window=hud, anchor="center", tags="content")

class AdminDashboard(tk.Frame):
    def __init__(self, parent, controller):
        super().__init__(parent, bg=COLORS["bg"])
        self.controller = controller
        
        # Layer 1: Fixed header overlay (using Canvas for true transparency)
        self.header = tk.Canvas(self, bg="#000000", highlightthickness=0)
        self.header.place(x=0, y=0, relwidth=1, height=150)
        
        # Layer 2: Scrollable content area (transparent canvas over static bg)
        content_area = tk.Frame(self, bg="")
        content_area.place(x=0, y=150, relwidth=1, relheight=1, height=-150)
        
        self.scroll_canv = tk.Canvas(content_area, bg="#080808", highlightthickness=0)
        
        self.scroll_y = 0
        
        # Inner frame for table content
        self.l = tk.Frame(self.scroll_canv, bg="#0a0a0a", padx=30, pady=20)
        self.win_id = self.scroll_canv.create_window(0, 0, window=self.l, anchor="nw")
        
        def update_scroll_bar():
            content_h = max(1, self.l.winfo_height())
            visible_h = max(1, self.scroll_canv.winfo_height())
            if content_h <= visible_h:
                self.sb.set(0.0, 1.0)
            else:
                first = self.scroll_y / content_h
                last = (self.scroll_y + visible_h) / content_h
                self.sb.set(first, last)

        def scroll_to(y_pos):
            content_h = self.l.winfo_height()
            visible_h = self.scroll_canv.winfo_height()
            max_scroll = max(0, content_h - visible_h)
            self.scroll_y = min(max(0, y_pos), max_scroll)
            
            width = min(self.scroll_canv.winfo_width() - 120, 1100)
            x_pos = (self.scroll_canv.winfo_width() - width) / 2
            self.scroll_canv.coords(self.win_id, x_pos, -self.scroll_y)
            update_scroll_bar()

        def on_scrollbar_scroll(*args):
            if args[0] == "moveto":
                fraction = float(args[1])
                content_h = self.l.winfo_height()
                scroll_to(int(fraction * content_h))
            elif args[0] == "scroll":
                number = int(args[1])
                if args[2] == "units":
                    scroll_to(self.scroll_y + number * 40)
                elif args[2] == "pages":
                    visible_h = self.scroll_canv.winfo_height()
                    scroll_to(self.scroll_y + number * visible_h)

        def on_mousewheel(e):
            scroll_to(self.scroll_y - int(e.delta / 120) * 40)

        self.sb = tk.Scrollbar(content_area, orient="vertical", command=on_scrollbar_scroll)
        self.sb.pack(side="right", fill="y")
        self.scroll_canv.pack(side="left", fill="both", expand=True)

        self.l.bind("<Configure>", lambda e: scroll_to(self.scroll_y))
        
        def on_canvas_configure(e):
            width = min(e.width - 120, 1100)
            self.scroll_canv.itemconfig(self.win_id, width=width)
            scroll_to(self.scroll_y)
            
        self.scroll_canv.bind("<Configure>", on_canvas_configure)
        self.scroll_canv.bind_all("<MouseWheel>", on_mousewheel)
        
        self.raw_bg = None
        self.bind("<Configure>", self.on_resize)
        self.load_background()
 
    def load_background(self):
        try:
            if SEARCHRESULT_BG_PATH.exists():
                self.raw_bg = Image.open(SEARCHRESULT_BG_PATH)
            elif DASHBOARD_BG_PATH.exists():
                self.raw_bg = Image.open(DASHBOARD_BG_PATH)
            self.update_bg()
        except: pass
        self.render()
 
    def update_bg(self):
        w, h = self.winfo_width(), self.winfo_height()
        if w > 1 and h > 1 and self.raw_bg:
            img = self.raw_bg.resize((w, h), Image.Resampling.LANCZOS)
            img = ImageEnhance.Brightness(img).enhance(0.25)
            
            # Crop top 150px for header canvas
            header_img = img.crop((0, 0, w, 150))
            self.header_photo = ImageTk.PhotoImage(header_img)
            self.header.delete("bg")
            self.header.create_image(0, 0, image=self.header_photo, anchor="nw", tags="bg")
            
            # Crop bottom part → draw on scroll_canv (zero scroll coordinates, zero glitch)
            body_img = img.crop((0, 150, w, h))
            self.bg_photo = ImageTk.PhotoImage(body_img)
            self.scroll_canv.delete("bg")
            self.scroll_canv.create_image(0, 0, image=self.bg_photo, anchor="nw", tags="bg")
            self.scroll_canv.tag_lower("bg")
            
            self.render_header()
 
    def render_header(self):
        self.header.delete("content")
        w = self.winfo_width()
        
        # Header title
        self.header.create_text(60, 45, text="ADMIN PANEL", fill=COLORS["primary"], font=("Impact", 32), anchor="w", tags="content")
        
        # Disconnect button
        disc_tag = "disconnect_btn"
        self.header.create_text(w - 60, 45, text="DISCONNECT", fill="#ff3b3b", font=("Segoe UI", 9, "bold"), anchor="e", tags=("content", disc_tag))
        self.header.tag_bind(disc_tag, "<Button-1>", lambda e: self.controller.show_frame("LoginScreen"))
        self.header.tag_bind(disc_tag, "<Enter>", lambda e: [self.header.itemconfig(disc_tag, fill="#ff6b6b"), self.header.config(cursor="hand2")])
        self.header.tag_bind(disc_tag, "<Leave>", lambda e: [self.header.itemconfig(disc_tag, fill="#ff3b3b"), self.header.config(cursor="")])
        
        # Users Tab (Active)
        self.header.create_rectangle(60, 85, 160, 125, fill="#222222", outline="", tags="content")
        self.header.create_text(110, 105, text="USERS", fill="#ffffff", font=("Segoe UI", 10, "bold"), justify="center", tags="content")
        
        # History Tab (Inactive)
        hist_tag = "history_tab"
        self.header.create_text(240, 105, text="TEST HISTORY", fill="#666666", font=("Segoe UI", 10, "bold"), justify="center", tags=("content", hist_tag))
        self.header.tag_bind(hist_tag, "<Button-1>", lambda e: self.controller.show_frame("AdminHistoryScreen"))
        self.header.tag_bind(hist_tag, "<Enter>", lambda e: [self.header.itemconfig(hist_tag, fill="#ffffff"), self.header.config(cursor="hand2")])
        self.header.tag_bind(hist_tag, "<Leave>", lambda e: [self.header.itemconfig(hist_tag, fill="#666666"), self.header.config(cursor="")])
 
    def on_resize(self, e):
        self.update_bg()
 
    def render(self):
        try:
            for w in self.l.winfo_children(): w.destroy()
            users = load_users()
            current_user = self.controller.current_user or {"email": "admin@gmail.com", "id": 0}
            
            # Table Header
            h = tk.Frame(self.l, bg="#0a0a0a", pady=10, padx=20)
            h.pack(fill="x")
            h.columnconfigure(0, minsize=260)
            h.columnconfigure(1, minsize=150)
            h.columnconfigure(2, minsize=150)
            h.columnconfigure(3, weight=1)
            tk.Label(h, text="USER", fg=COLORS["primary"], bg="#0a0a0a", font=("Segoe UI", 10, "bold"), anchor="w").grid(row=0, column=0, sticky="w")
            tk.Label(h, text="ROLE", fg=COLORS["primary"], bg="#0a0a0a", font=("Segoe UI", 10, "bold"), anchor="w").grid(row=0, column=1, sticky="w")
            tk.Label(h, text="STATUS", fg=COLORS["primary"], bg="#0a0a0a", font=("Segoe UI", 10, "bold"), anchor="w").grid(row=0, column=2, sticky="w")
            tk.Label(h, text="ACTIONS", fg=COLORS["primary"], bg="#0a0a0a", font=("Segoe UI", 10, "bold"), anchor="w").grid(row=0, column=3, sticky="w")
 
            for u in users:
                if not isinstance(u, dict): continue
                
                u_id = u.get('id', u.get('email', 'unknown'))
                curr_id = current_user.get('id', current_user.get('email', 'admin'))
                
                row_bg = "#161616"
                r = tk.Frame(self.l, bg=row_bg, pady=10, padx=20, highlightthickness=1, highlightbackground="#1f1f1f")
                r.pack(fill="x", pady=4)
                r.columnconfigure(0, minsize=260)
                r.columnconfigure(1, minsize=150)
                r.columnconfigure(2, minsize=150)
                r.columnconfigure(3, weight=1)
                
                tk.Label(r, text=u.get('name', 'Anonymous'), fg=COLORS["text"], bg=row_bg, anchor="w", font=FONTS["body"]).grid(row=0, column=0, sticky="w")
                
                role_col = COLORS["secondary"] if u.get('role') == 'admin' else COLORS["text_dim"]
                tk.Label(r, text=u.get('role', 'user').upper(), fg=role_col, bg=row_bg, anchor="w", font=("Segoe UI", 9, "bold")).grid(row=0, column=1, sticky="w")
                
                stat_col = COLORS["success"] if u.get('status') == 'active' else "#ef4444"
                tk.Label(r, text=u.get('status', 'active').upper(), fg=stat_col, bg=row_bg, anchor="w", font=("Segoe UI", 9, "bold")).grid(row=0, column=2, sticky="w")
                
                acts = tk.Frame(r, bg=row_bg)
                acts.grid(row=0, column=3, sticky="w")
                
                edit_btn = tk.Button(acts, text="EDIT", bg="#1a1a1a", fg=COLORS["accent"], relief="flat", activebackground="#2a2a2a", activeforeground="#fff", font=("Segoe UI", 8, "bold"), padx=12, pady=4,
                          command=lambda user=u: self.controller.show_frame("AdminEditUserScreen", target_user=user))
                edit_btn.pack(side="left", padx=(0, 10))
                edit_btn.bind("<Enter>", lambda e, b=edit_btn: b.config(bg="#2a2a2a", fg="#fff"))
                edit_btn.bind("<Leave>", lambda e, b=edit_btn: b.config(bg="#1a1a1a", fg=COLORS["accent"]))
                
                if u_id != curr_id:
                    del_btn = tk.Button(acts, text="DELETE", fg="#ef4444", bg="#1a1a1a", relief="flat", activebackground="#2a2a2a", activeforeground="#ff6b6b", font=("Segoe UI", 8, "bold"), padx=12, pady=4,
                               command=lambda email=u.get('email'): self.delete_user_by_email(email))
                    del_btn.pack(side="left")
                    del_btn.bind("<Enter>", lambda e, b=del_btn: b.config(bg="#2a2a2a", fg="#ff6b6b"))
                    del_btn.bind("<Leave>", lambda e, b=del_btn: b.config(bg="#1a1a1a", fg="#ef4444"))

        except Exception as e:
            print(f"Admin Render Error: {e}")
            tk.Label(self.l, text="NEURAL DATA SYNCHRONIZATION ERROR", fg="#ef4444", bg="#080808", font=("Impact", 18)).pack(pady=20)

    def delete_user_by_email(self, email):
        if not email: return
        if messagebox.askyesno("Confirm Delete", f"Permanently delete identity '{email}'?"):
            users = load_users()
            new_users = [u for u in users if u.get('email') != email]
            save_users(new_users)
            self.render()

class AdminHistoryScreen(tk.Frame):
    def __init__(self, parent, controller):
        super().__init__(parent, bg=COLORS["bg"])
        self.controller = controller
        
        # Layer 1: Fixed header overlay (using Canvas for true transparency)
        self.header = tk.Canvas(self, bg="#000000", highlightthickness=0)
        self.header.place(x=0, y=0, relwidth=1, height=150)
        
        # Layer 2: Scrollable content area (transparent canvas over static bg)
        content_area = tk.Frame(self, bg="")
        content_area.place(x=0, y=150, relwidth=1, relheight=1, height=-150)
        
        self.scroll_canv = tk.Canvas(content_area, bg="#080808", highlightthickness=0)
        
        self.scroll_y = 0
        
        # Inner frame for table content
        self.l = tk.Frame(self.scroll_canv, bg="#0a0a0a", padx=30, pady=20)
        self.win_id = self.scroll_canv.create_window(0, 0, window=self.l, anchor="nw")
        
        def update_scroll_bar():
            content_h = max(1, self.l.winfo_height())
            visible_h = max(1, self.scroll_canv.winfo_height())
            if content_h <= visible_h:
                self.sb.set(0.0, 1.0)
            else:
                first = self.scroll_y / content_h
                last = (self.scroll_y + visible_h) / content_h
                self.sb.set(first, last)

        def scroll_to(y_pos):
            content_h = self.l.winfo_height()
            visible_h = self.scroll_canv.winfo_height()
            max_scroll = max(0, content_h - visible_h)
            self.scroll_y = min(max(0, y_pos), max_scroll)
            
            width = min(self.scroll_canv.winfo_width() - 120, 1100)
            x_pos = (self.scroll_canv.winfo_width() - width) / 2
            self.scroll_canv.coords(self.win_id, x_pos, -self.scroll_y)
            update_scroll_bar()

        def on_scrollbar_scroll(*args):
            if args[0] == "moveto":
                fraction = float(args[1])
                content_h = self.l.winfo_height()
                scroll_to(int(fraction * content_h))
            elif args[0] == "scroll":
                number = int(args[1])
                if args[2] == "units":
                    scroll_to(self.scroll_y + number * 40)
                elif args[2] == "pages":
                    visible_h = self.scroll_canv.winfo_height()
                    scroll_to(self.scroll_y + number * visible_h)

        def on_mousewheel(e):
            scroll_to(self.scroll_y - int(e.delta / 120) * 40)

        self.sb = tk.Scrollbar(content_area, orient="vertical", command=on_scrollbar_scroll)
        self.sb.pack(side="right", fill="y")
        self.scroll_canv.pack(side="left", fill="both", expand=True)

        self.l.bind("<Configure>", lambda e: scroll_to(self.scroll_y))
        
        def on_canvas_configure(e):
            width = min(e.width - 120, 1100)
            self.scroll_canv.itemconfig(self.win_id, width=width)
            scroll_to(self.scroll_y)
            
        self.scroll_canv.bind("<Configure>", on_canvas_configure)
        self.scroll_canv.bind_all("<MouseWheel>", on_mousewheel)
        
        self.raw_bg = None
        self.bind("<Configure>", self.on_resize)
        self.load_background()

    def load_background(self):
        try:
            if SEARCHRESULT_BG_PATH.exists():
                self.raw_bg = Image.open(SEARCHRESULT_BG_PATH)
            elif DASHBOARD_BG_PATH.exists():
                self.raw_bg = Image.open(DASHBOARD_BG_PATH)
            self.update_bg()
        except: pass
        self.render()

    def update_bg(self):
        w, h = self.winfo_width(), self.winfo_height()
        if w > 1 and h > 1 and self.raw_bg:
            img = self.raw_bg.resize((w, h), Image.Resampling.LANCZOS)
            img = ImageEnhance.Brightness(img).enhance(0.25)
            
            # Crop top 150px for header canvas
            header_img = img.crop((0, 0, w, 150))
            self.header_photo = ImageTk.PhotoImage(header_img)
            self.header.delete("bg")
            self.header.create_image(0, 0, image=self.header_photo, anchor="nw", tags="bg")
            
            # Crop bottom part → draw on scroll_canv (zero scroll coordinates, zero glitch)
            body_img = img.crop((0, 150, w, h))
            self.bg_photo = ImageTk.PhotoImage(body_img)
            self.scroll_canv.delete("bg")
            self.scroll_canv.create_image(0, 0, image=self.bg_photo, anchor="nw", tags="bg")
            self.scroll_canv.tag_lower("bg")
            
            self.render_header()

    def render_header(self):
        self.header.delete("content")
        w = self.winfo_width()
        
        # Header title
        self.header.create_text(60, 45, text="ADMIN PANEL", fill=COLORS["primary"], font=("Impact", 32), anchor="w", tags="content")
        
        # Disconnect button
        disc_tag = "disconnect_btn"
        self.header.create_text(w - 60, 45, text="DISCONNECT", fill="#ff3b3b", font=("Segoe UI", 9, "bold"), anchor="e", tags=("content", disc_tag))
        self.header.tag_bind(disc_tag, "<Button-1>", lambda e: self.controller.show_frame("LoginScreen"))
        self.header.tag_bind(disc_tag, "<Enter>", lambda e: [self.header.itemconfig(disc_tag, fill="#ff6b6b"), self.header.config(cursor="hand2")])
        self.header.tag_bind(disc_tag, "<Leave>", lambda e: [self.header.itemconfig(disc_tag, fill="#ff3b3b"), self.header.config(cursor="")])
        
        # Clear History button
        clear_tag = "clear_history_btn"
        self.header.create_text(w - 180, 45, text="CLEAR HISTORY", fill=COLORS["accent"], font=("Segoe UI", 9, "bold"), anchor="e", tags=("content", clear_tag))
        self.header.tag_bind(clear_tag, "<Button-1>", lambda e: self.clear_history_prompt())
        self.header.tag_bind(clear_tag, "<Enter>", lambda e: [self.header.itemconfig(clear_tag, fill="#ffffff"), self.header.config(cursor="hand2")])
        self.header.tag_bind(clear_tag, "<Leave>", lambda e: [self.header.itemconfig(clear_tag, fill=COLORS["accent"]), self.header.config(cursor="")])
        
        # Users Tab (Inactive)
        users_tag = "users_tab"
        self.header.create_text(110, 105, text="USERS", fill="#666666", font=("Segoe UI", 10, "bold"), justify="center", tags=("content", users_tag))
        self.header.tag_bind(users_tag, "<Button-1>", lambda e: self.controller.show_frame("AdminDashboard"))
        self.header.tag_bind(users_tag, "<Enter>", lambda e: [self.header.itemconfig(users_tag, fill="#ffffff"), self.header.config(cursor="hand2")])
        self.header.tag_bind(users_tag, "<Leave>", lambda e: [self.header.itemconfig(users_tag, fill="#666666"), self.header.config(cursor="")])
        
        # History Tab (Active)
        self.header.create_rectangle(180, 85, 300, 125, fill="#222222", outline="", tags="content")
        self.header.create_text(240, 105, text="TEST HISTORY", fill="#ffffff", font=("Segoe UI", 10, "bold"), justify="center", tags="content")

    def on_resize(self, e):
        self.update_bg()

    def render(self):
        try:
            for w in self.l.winfo_children(): w.destroy()
            history = load_history()
            
            # Header
            hh = tk.Frame(self.l, bg="#0a0a0a", pady=10, padx=20)
            hh.pack(fill="x")
            hh.columnconfigure(0, minsize=260)
            hh.columnconfigure(1, minsize=150)
            hh.columnconfigure(2, minsize=150)
            hh.columnconfigure(3, weight=1)
            tk.Label(hh, text="USER EMAIL", fg=COLORS["primary"], bg="#0a0a0a", font=("Segoe UI", 10, "bold"), anchor="w").grid(row=0, column=0, sticky="w")
            tk.Label(hh, text="TYPE", fg=COLORS["primary"], bg="#0a0a0a", font=("Segoe UI", 10, "bold"), anchor="w").grid(row=0, column=1, sticky="w")
            tk.Label(hh, text="RESULT MOOD", fg=COLORS["primary"], bg="#0a0a0a", font=("Segoe UI", 10, "bold"), anchor="w").grid(row=0, column=2, sticky="w")
            tk.Label(hh, text="TIMESTAMP", fg=COLORS["primary"], bg="#0a0a0a", font=("Segoe UI", 10, "bold"), anchor="w").grid(row=0, column=3, sticky="w")

            if not history:
                tk.Label(self.l, text="NO TEST HISTORY FOUND", fg=COLORS["text_dim"], bg="#0a0a0a", font=("Segoe UI", 11, "italic")).pack(pady=40)
                return

            for entry in reversed(history):
                if not isinstance(entry, dict): continue
                row_bg = "#161616"
                hr = tk.Frame(self.l, bg=row_bg, pady=10, padx=20, highlightthickness=1, highlightbackground="#1f1f1f")
                hr.pack(fill="x", pady=4)
                hr.columnconfigure(0, minsize=260)
                hr.columnconfigure(1, minsize=150)
                hr.columnconfigure(2, minsize=150)
                hr.columnconfigure(3, weight=1)
                
                tk.Label(hr, text=entry.get('email', 'N/A'), fg=COLORS["text"], bg=row_bg, anchor="w", font=("Segoe UI", 9)).grid(row=0, column=0, sticky="w")
                tk.Label(hr, text=entry.get('type', 'Unknown').upper(), fg=COLORS["accent"], bg=row_bg, anchor="w", font=("Segoe UI", 9, "bold")).grid(row=0, column=1, sticky="w")
                tk.Label(hr, text=str(entry.get('mood', 'N/A')).upper(), fg=COLORS["success"], bg=row_bg, anchor="w", font=("Segoe UI", 9, "bold")).grid(row=0, column=2, sticky="w")
                
                time_f = tk.Frame(hr, bg=row_bg)
                time_f.grid(row=0, column=3, sticky="w")
                
                tk.Label(time_f, text=entry.get('timestamp', 'N/A'), fg=COLORS["text_dim"], bg=row_bg, anchor="w", font=("Segoe UI", 8)).pack(side="left")
                
                if entry.get('details'):
                    tk.Label(time_f, text=f"({entry['details']})", fg="#666", bg=row_bg, font=("Segoe UI", 8, "italic")).pack(side="left", padx=10)

        except Exception as e:
            print(f"History Render Error: {e}")
            tk.Label(self.l, text="ERROR LOADING HISTORY RECORDS", fg="#ef4444", bg="#0a0a0a", font=("Impact", 18)).pack(pady=20)

    def clear_history_prompt(self):
        if messagebox.askyesno("Confirm Clear", "Are you sure you want to permanently delete all test history records?"):
            save_history([])
            self.render()

class AdminEditUserScreen(tk.Frame):
    def __init__(self, parent, controller, target_user=None):
        super().__init__(parent, bg=COLORS["bg"])
        self.controller = controller
        self.target = target_user or {}
        
        self.canvas = tk.Canvas(self, bg=COLORS["bg"], highlightthickness=0)
        self.canvas.pack(fill="both", expand=True)
        
        self.raw_bg = None
        self.bind("<Configure>", self.on_resize)
        self.load_background()

    def load_background(self):
        try:
            if SEARCHRESULT_BG_PATH.exists():
                self.raw_bg = Image.open(SEARCHRESULT_BG_PATH)
                self.update_bg()
            else:
                self.render_content()
        except:
            self.render_content()

    def update_bg(self):
        w, h = self.winfo_width(), self.winfo_height()
        if w > 1 and h > 1:
            if self.raw_bg:
                img = self.raw_bg.resize((w, h), Image.Resampling.LANCZOS)
                img = ImageEnhance.Brightness(img).enhance(0.25)
                self.bg_photo = ImageTk.PhotoImage(img)
                self.canvas.create_image(0, 0, image=self.bg_photo, anchor="nw")
            self.render_content()

    def on_resize(self, e):
        self.update_bg()

    def render_content(self):
        self.canvas.delete("content")
        w, h = self.winfo_width(), self.winfo_height()
        if w < 10: return
        
        c = tk.Frame(self.canvas, bg=COLORS["bg"], padx=40, pady=30, highlightthickness=1, highlightbackground=COLORS["primary"])
        
        tk.Label(c, text="EDIT USER", fg=COLORS["text"], bg=COLORS["bg"], font=FONTS["h1"]).pack(pady=(0, 20))
        
        self.n = PremiumEntry(c, "Name", initial=self.target.get('name', ''))
        self.n.pack(fill="x", pady=5)
        
        self.e = PremiumEntry(c, "Email", initial=self.target.get('email', ''))
        self.e.pack(fill="x", pady=5)
        
        tk.Label(c, text="ROLE", fg=COLORS["primary"], bg=COLORS["bg"], font=("Segoe UI", 9, "bold")).pack(anchor="w", pady=(15, 5))
        self.role_var = tk.StringVar(value=self.target.get('role', 'user'))
        rm = tk.OptionMenu(c, self.role_var, "user", "admin")
        rm.config(bg=COLORS["input_bg"], fg=COLORS["text"], highlightthickness=0, relief="flat")
        rm.pack(fill="x")
        
        tk.Label(c, text="STATUS", fg=COLORS["primary"], bg=COLORS["bg"], font=("Segoe UI", 9, "bold")).pack(anchor="w", pady=(15, 5))
        self.stat_var = tk.StringVar(value=self.target.get('status', 'active'))
        sm = tk.OptionMenu(c, self.stat_var, "active", "disabled")
        sm.config(bg=COLORS["input_bg"], fg=COLORS["text"], highlightthickness=0, relief="flat")
        sm.pack(fill="x")
        
        self.p = PremiumEntry(c, "New Password (Leave blank to keep)", show="*")
        self.p.pack(fill="x", pady=(20, 5))
        
        btn_f = tk.Frame(c, bg=COLORS["bg"], pady=20)
        btn_f.pack(fill="x")
        
        PremiumButton(btn_f, "UPDATE USER", self.upd, width=240, color=COLORS["primary"]).pack(side="left")
        tk.Button(btn_f, text="CANCEL", fg=COLORS["text_dim"], bg=COLORS["bg"], relief="flat", command=lambda: self.controller.show_frame("AdminDashboard")).pack(side="right")
        
        self.canvas.create_window(w/2, h/2, window=c, anchor="center", tags="content")

    def upd(self):
        us = load_users()
        target_email = self.target.get('email')
        for u in us:
            if u.get('email') == target_email:
                u['name'] = self.n.get().strip()
                u['email'] = self.e.get().strip()
                u['role'] = self.role_var.get()
                u['status'] = self.stat_var.get()
                pw = self.p.get().strip()
                if pw: u['password'] = pw
        save_users(us)
        messagebox.showinfo("Success", "User updated successfully.")
        self.controller.show_frame("AdminDashboard")

if __name__ == "__main__":
    app = MoodGridApp(); app.mainloop()
