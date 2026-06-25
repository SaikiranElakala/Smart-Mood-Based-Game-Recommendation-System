import sys
from pathlib import Path
backend_path = Path(__file__).parent / "backend"
sys.path.append(str(backend_path))

from desktop_app import GAMES_DATA
print("Columns in GAMES_DATA:", GAMES_DATA.columns.tolist())
print("First row:\n", GAMES_DATA.iloc[0].to_dict() if not GAMES_DATA.empty else "Empty")
