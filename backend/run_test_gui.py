import sys
from pathlib import Path
backend_path = Path(__file__).parent / "backend"
sys.path.append(str(backend_path))

from desktop_app import MoodGridApp, GAMES_DATA

print("Initializing test app...")
app = MoodGridApp()

# Mock current user
app.current_user = {"name": "kiran", "age_group": "Young Adult", "gender": "Male", "role": "user"}

# Find Red Dead Redemption 2
game_series = GAMES_DATA[GAMES_DATA["Game_Name"].str.lower().str.contains("red dead", na=False)].iloc[0]
print("Found game:", game_series.get("Game_Name"))

print("Showing GameDetailScreen...")
app.show_frame("GameDetailScreen", game=game_series)

# Process events so the screen maps and configure event fires
print("Processing Tkinter events...")
app.update_idletasks()
app.update()

print("Destroying test app...")
app.destroy()
print("Test completed.")
