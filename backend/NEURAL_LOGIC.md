# MoodOutlaw: Neural Architecture & Logic

This document explains the technical and psychological logic behind the MoodOutlaw Gaming Recommendation System.

---

## 1. The Mood Detection Engine (Brain)
**Dataset**: `final_questionnaire_dataset.csv` (71,700 Rows)

The system uses a Machine Learning approach to detect human emotions based on behavioral features.

### How the 71,700 Rows are Used:
- **Pattern Recognition**: Each row represents a specific combination of Energy, Stress, Social Preference, and Focus.
- **Statistical Accuracy**: With over 71,000 samples, the "Neural Analysis" model can differentiate between subtle shifts in mood (e.g., the difference between being "Relaxed" and being "Bored").
- **Real-time Inference**: When you take the **Mood Test**, your answers are compared against these 71,700 patterns to find the highest probability match for your current state.

---

## 2. The Personalization Engine (Library)
**Dataset**: `game_dataset.csv` (149 Games)

Once a mood is detected, the system applies a **Multi-Factor Filter** to select the perfect games.

### The Age Categorization (Biological Logic):
- **Kids (0-12)**: Focused on creativity, safety, and simple mechanics. (e.g., *Minecraft*, *LEGO*)
- **Teen (13-17)**: Focused on competition, social interaction, and high-intensity action. (e.g., *Fortnite*, *Valorant*)
- **Young Adult (18-25)**: Focused on exploration, complex narratives, and challenging gameplay. (e.g., *Elden Ring*, *Cyberpunk*)
- **Adult (26+)**: Focused on strategy, simulation, and deep immersion. (e.g., *Civilization VI*, *Cities: Skylines*)

### The Gender Identity (Biological Factor):
- **Male**: Targeted towards action, competition, strategy, and high-intensity immersion.
- **Female**: Targeted towards cozy simulations, emotional narratives, and creative puzzle-solving.
- **Other/All**: Universal titles that cross gender boundaries, focusing on pure gameplay fun.

---

## 3. The Psychological Mapping (Mood Logic)
We divide the 149 games into moods based on how they affect the player's brain:

| Detected Mood | Game Strategy | Why? |
| :--- | :--- | :--- |
| **Angry** | Cathartic Action | High-speed combat allows players to release tension safely. |
| **Stressed** | Zen Simulation | Peaceful, low-stakes activities help lower cortisol levels. |
| **Sad** | Emotional/Cozy | Narrative-driven or "warm" games provide comfort and empathy. |
| **Bored** | Infinite Sandbox | Deep, complex systems keep the brain engaged and curious. |
| **Happy** | Celebration | Vibrant, fun, and socially rewarding games amplify the joy. |

---

## 4. Randomization & Variety
To ensure a fresh experience every time:
1. The system filters by **Mood**.
2. It filters by **Neural Identity (Age)**.
3. It filters by **Gender Identity**.
4. It filters by **Energy Level (Intensity)**.
5. From the resulting pool, it **Shuffles (Randomizes)** all matches.
5. It presents the **Top 5** results to the user.

This ensures that even with the same mood and age, you will discover different games from the 149-title library!
