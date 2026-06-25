import sys
import os
from pathlib import Path

# Add backend directory to sys.path so we can import from it
backend_path = Path(__file__).parent / "backend"
sys.path.append(str(backend_path))

try:
    from desktop_app import MoodGridApp
    
    if __name__ == "__main__":
        print("Launching MoodGrid Desktop Application...")
        app = MoodGridApp()
        app.mainloop()
except ImportError as e:
    print(f"Error: Could not find desktop_app.py in the backend folder. {e}")
    sys.exit(1)
except Exception as e:
    print(f"An unexpected error occurred: {e}")
    sys.exit(1)
