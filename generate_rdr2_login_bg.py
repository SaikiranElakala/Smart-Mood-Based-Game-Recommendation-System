from PIL import Image, ImageDraw, ImageFilter
import math

# Create Red Dead Redemption 2 inspired login background
width, height = 1920, 1080

# Create image
img = Image.new('RGB', (width, height))
draw = ImageDraw.Draw(img, 'RGBA')

# Create dramatic red/orange gradient background (top to bottom)
for y in range(height):
    # Transition from red at top to orange in middle to dark at bottom
    if y < height * 0.6:
        # Red to orange gradient (top 60%)
        ratio = y / (height * 0.6)
        r = int(255 - ratio * 50)
        g = int(20 + ratio * 80)
        b = int(0)
    else:
        # Orange to dark (bottom 40%)
        ratio = (y - height * 0.6) / (height * 0.4)
        r = int(205 - ratio * 155)
        g = int(100 - ratio * 80)
        b = int(0 - ratio * 20)
    
    draw.line([(0, y), (width, y)], fill=(r, g, b))

# Add the large sun/circle in the middle-upper area
sun_x, sun_y = width / 2, height * 0.35
sun_radius = 280

# Sun glow (multiple layers)
for r in range(sun_radius, 0, 20):
    alpha = int(100 * (1 - r / sun_radius))
    color = (255, 150 + int(50 * (r / sun_radius)), 0, alpha)
    draw.ellipse([(sun_x - r, sun_y - r), (sun_x + r, sun_y + r)], 
                fill=None, outline=color, width=2)

# Sun core
draw.ellipse([(sun_x - sun_radius, sun_y - sun_radius), 
             (sun_x + sun_radius, sun_y + sun_radius)],
            fill=(255, 160, 0), outline=None)

# Add sun texture/lines
for angle in range(0, 360, 15):
    rad = math.radians(angle)
    x1 = sun_x + sun_radius * 0.7 * math.cos(rad)
    y1 = sun_y + sun_radius * 0.7 * math.sin(rad)
    x2 = sun_x + sun_radius * math.cos(rad)
    y2 = sun_y + sun_radius * math.sin(rad)
    draw.line([(x1, y1), (x2, y2)], fill=(200, 100, 0, 150), width=3)

# Create silhouettes at bottom
silhouette_y = height * 0.65

# Ground/grass line
grass_points = []
for x in range(0, width + 50, 50):
    y = silhouette_y + math.sin(x * 0.005) * 20 - 30
    grass_points.append((x, y))

if len(grass_points) > 1:
    for i in range(len(grass_points) - 1):
        draw.line([grass_points[i], grass_points[i+1]], fill=(0, 0, 0), width=3)

# Draw rough grass texture
for x in range(0, width, 30):
    y = silhouette_y - 30
    grass_height = 40 + (x % 50)
    draw.polygon([(x, y), (x + 20, y - grass_height), (x + 40, y)], fill=(0, 0, 0))

# Create silhouettes of people at horizon
silhouette_y = height * 0.58
people_positions = [
    (width * 0.15, 80),
    (width * 0.25, 100),
    (width * 0.35, 90),
    (width * 0.5, 110),  # Tallest/main character
    (width * 0.65, 100),
    (width * 0.75, 95),
    (width * 0.85, 85),
]

for x, height_person in people_positions:
    # Draw simple silhouettes (rectangles with heads)
    # Body
    draw.rectangle([(x - 20, silhouette_y - height_person),
                   (x + 20, silhouette_y - 20)],
                  fill=(0, 0, 0), outline=None)
    # Head
    draw.ellipse([(x - 18, silhouette_y - height_person - 30),
                 (x + 18, silhouette_y - height_person)],
                fill=(0, 0, 0), outline=None)
    # Arms
    draw.line([(x - 20, silhouette_y - height_person + 20),
              (x - 40, silhouette_y - height_person - 10)],
             fill=(0, 0, 0), width=6)
    draw.line([(x + 20, silhouette_y - height_person + 20),
              (x + 40, silhouette_y - height_person)],
             fill=(0, 0, 0), width=6)

# Add vignette effect (darker edges)
for y in range(height):
    for x in range(width):
        # Distance from center
        dist_x = abs(x - width/2)
        dist_y = abs(y - height/2)
        dist = math.sqrt(dist_x**2 + dist_y**2)
        max_dist = math.sqrt((width/2)**2 + (height/2)**2)
        
        vignette_intensity = max(0, (dist / max_dist - 0.5) * 2)
        if vignette_intensity > 0:
            px = img.getpixel((x, y))
            px = tuple(int(c * (1 - vignette_intensity * 0.3)) for c in px[:3])
            img.putpixel((x, y), px)

# Apply subtle blur for artistic effect
img = img.filter(ImageFilter.GaussianBlur(radius=2))

# Save
output_path = 'backend/assets/login_bg.png'
img.save(output_path)
print(f"✅ RDR2-style login background created: {output_path}")
print(f"Image size: 1920x1080px")
print(f"Style: Red Dead Redemption 2 - Dramatic red sunset with silhouettes")
