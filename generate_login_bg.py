from PIL import Image, ImageDraw, ImageFilter
import random

# Create a professional AAA gaming background for login screen
width, height = 1920, 1080

# Create base image with dark gaming theme
img = Image.new('RGB', (width, height))
draw = ImageDraw.Draw(img, 'RGBA')

# Create sophisticated dark gradient (top-left to bottom-right)
# Dark blue to dark purple - professional gaming look
for x in range(width):
    for y in range(height):
        # Complex gradient from dark blue to purple
        r = int(10 + (x / width) * 40 + (y / height) * 30)
        g = int(15 + (x / width) * 25)
        b = int(40 + (x / width) * 60 + (y / height) * 50)
        
        draw.point((x, y), fill=(r, g, b))

# Add diagonal power lines/tech stripes (circuit-like pattern)
stripe_width = 3
stripe_spacing = 80
stripe_color_dark = (50, 100, 200, 40)
stripe_color_light = (100, 150, 255, 60)

for i in range(-height, width, stripe_spacing):
    # Dark stripes
    points = [(i, 0), (i + stripe_width, 0), (i + stripe_width + height, height), (i + height, height)]
    draw.polygon(points, fill=stripe_color_dark)
    
    # Light accent stripes
    points_light = [(i + stripe_spacing//2, 0), (i + stripe_spacing//2 + stripe_width, 0),
                    (i + stripe_spacing//2 + stripe_width + height, height), (i + stripe_spacing//2 + height, height)]
    draw.polygon(points_light, fill=stripe_color_light)

# Add geometric circuit nodes (professional tech look)
circuit_points = [
    (300, 200, 80),
    (1600, 300, 100),
    (1800, 800, 90),
    (400, 900, 120),
    (1000, 150, 85),
]

for x, y, radius in circuit_points:
    # Outer glow
    for r in range(radius, 0, 8):
        alpha = int(60 * (1 - r / radius))
        draw.ellipse([(x-r, y-r), (x+r, y+r)], outline=(100, 180, 255, alpha), width=2)
    
    # Core bright point
    draw.ellipse([(x-radius//4, y-radius//4), (x+radius//4, y+radius//4)], fill=(200, 220, 255, 180))

# Add connecting lines between nodes (circuit connections)
connections = [
    ((300, 200), (1600, 300), (100, 180, 255, 80)),
    ((1600, 300), (1800, 800), (150, 200, 255, 70)),
    ((1800, 800), (400, 900), (80, 160, 240, 75)),
    ((400, 900), (1000, 150), (120, 180, 260, 65)),
]

for (x1, y1), (x2, y2), color in connections:
    draw.line([(x1, y1), (x2, y2)], fill=color, width=2)

# Add subtle grid overlay (gaming HUD style)
grid_color = (60, 120, 200, 20)
grid_spacing = 120

for x in range(0, width, grid_spacing):
    draw.line([(x, 0), (x, height)], fill=grid_color, width=1)

for y in range(0, height, grid_spacing):
    draw.line([(0, y), (width, y)], fill=grid_color, width=1)

# Add tech lines at edges (frame effect)
draw.rectangle([(0, 0), (width-1, height-1)], outline=(100, 180, 255, 150), width=3)

# Add corner accent elements (professional gaming UI)
corner_size = 100
corner_color = (150, 200, 255, 100)

# Top-left corner
draw.line([(0, 0), (corner_size, 0)], fill=corner_color, width=3)
draw.line([(0, 0), (0, corner_size)], fill=corner_color, width=3)

# Top-right corner
draw.line([(width-corner_size, 0), (width, 0)], fill=corner_color, width=3)
draw.line([(width, 0), (width, corner_size)], fill=corner_color, width=3)

# Bottom-left corner
draw.line([(0, height-corner_size), (0, height)], fill=corner_color, width=3)
draw.line([(0, height), (corner_size, height)], fill=corner_color, width=3)

# Bottom-right corner
draw.line([(width-corner_size, height), (width, height)], fill=corner_color, width=3)
draw.line([(width, height-corner_size), (width, height)], fill=corner_color, width=3)

# Add diagonal accent lines (modern gaming aesthetic)
accent_color = (200, 100, 255, 80)
draw.line([(0, 0), (width, height)], fill=accent_color, width=2)
draw.line([(width, 0), (0, height)], fill=accent_color, width=2)

# Apply subtle blur for polished professional look
img = img.filter(ImageFilter.GaussianBlur(radius=3))

# Save the image
output_path = 'backend/assets/login_bg.png'
img.save(output_path)
print(f"✅ Professional gaming login background generated: {output_path}")
print(f"Image size: {width}x{height}px")
print(f"Style: AAA Gaming - Dark blue/purple with circuit nodes, tech lines, and professional UI")
