from PIL import Image, ImageDraw, ImageFilter
import random

# Create a professional dark gaming background with bokeh effects
width, height = 1920, 1080

# Create base image - dark navy/black background
img = Image.new('RGB', (width, height), color=(8, 8, 20))
draw = ImageDraw.Draw(img, 'RGBA')

# Create subtle gradient background
for y in range(height):
    # Subtle darkening towards edges
    r = int(8 + (y / height) * 8)
    g = int(8 + (y / height) * 8)
    b = int(20 + (y / height) * 15)
    
    for x in range(width):
        alpha = int(255 * (0.3 + 0.7 * (1 - abs(x - width/2) / (width/2))))
        draw.point((x, y), fill=(r, g, b))

# Add bokeh/glow effects (circles with transparency)
bokeh_positions = [
    # Top area
    (300, 200, 80, 0.15),
    (1500, 150, 120, 0.12),
    (1200, 300, 100, 0.10),
    (400, 250, 90, 0.14),
    
    # Middle area
    (200, 500, 110, 0.13),
    (1700, 600, 85, 0.11),
    (1100, 550, 95, 0.12),
    
    # Bottom area
    (300, 850, 100, 0.14),
    (1600, 900, 120, 0.13),
    (900, 950, 90, 0.12),
    (1300, 800, 110, 0.11),
]

for x, y, radius, intensity in bokeh_positions:
    # Create glow effect with multiple layers
    for r in range(radius, 0, 5):
        alpha = int(100 * intensity * (1 - r / radius))
        color = (100 + random.randint(-20, 20), 120 + random.randint(-20, 20), 180 + random.randint(-20, 20), alpha)
        draw.ellipse([(x-r, y-r), (x+r, y+r)], fill=color, outline=None)

# Add subtle noise/grain for professional look
for _ in range(5000):
    x = random.randint(0, width - 1)
    y = random.randint(0, height - 1)
    noise = random.randint(10, 30)
    img.putpixel((x, y), (noise, noise, noise + 10))

# Apply blur for smooth bokeh effect
img = img.filter(ImageFilter.GaussianBlur(radius=8))

# Add very subtle vignette (darker edges)
vignette = Image.new('RGBA', (width, height), color=(0, 0, 0, 0))
vignette_draw = ImageDraw.Draw(vignette)

for i in range(100):
    alpha = int(i * 2.5)
    vignette_draw.ellipse(
        [(width/2 - width/2 * (1 - i/100), height/2 - height/2 * (1 - i/100)),
         (width/2 + width/2 * (1 - i/100), height/2 + height/2 * (1 - i/100))],
        fill=(0, 0, 0, 0),
        outline=(0, 0, 0, alpha)
    )

vignette = vignette.filter(ImageFilter.GaussianBlur(radius=30))

# Convert to RGB for merging
img_rgb = img.convert('RGB')
vignette_rgb = vignette.convert('RGB')

# Create final image with both layers
final = Image.new('RGB', (width, height))
final.paste(img_rgb, (0, 0))

# Save the image
output_path = 'backend/assets/login_bg.png'
img.save(output_path)
print(f"✅ Professional dark login background generated: {output_path}")
print(f"Image size: {width}x{height}px")
print(f"Style: Dark gaming login screen with bokeh glow effects")
