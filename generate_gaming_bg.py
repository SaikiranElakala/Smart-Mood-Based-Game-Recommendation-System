from PIL import Image, ImageDraw, ImageFilter

# Create a gaming-themed background image
width, height = 1200, 800

# Create base image with gaming gradient colors
img = Image.new('RGB', (width, height))
draw = ImageDraw.Draw(img, 'RGBA')

# Create a gaming-style gradient background (dark with neon accents)
for x in range(width):
    # Dark purple to dark blue gradient
    r = int(30 + (x / width) * 50)
    g = int(20 + (x / width) * 40)
    b = int(60 + (x / width) * 100)
    
    draw.line([(x, 0), (x, height)], fill=(r, g, b))

# Add neon grid lines (cyberpunk style)
grid_spacing = 50
neon_cyan = (0, 255, 255, 80)
neon_magenta = (255, 0, 255, 60)

for x in range(0, width, grid_spacing):
    draw.line([(x, 0), (x, height)], fill=neon_cyan, width=1)

for y in range(0, height, grid_spacing):
    draw.line([(0, y), (width, y)], fill=neon_magenta, width=1)

# Add diagonal racing stripes (gaming aesthetic)
stripe_width = 20
for i in range(-height, width, stripe_width * 2):
    points = [(i, 0), (i + stripe_width, 0), (i + stripe_width + height, height), (i + height, height)]
    draw.polygon(points, fill=(255, 0, 128, 30))

# Add glowing orbs/circles (energy cores)
glow_positions = [
    (300, 200, 80),
    (900, 600, 120),
    (200, 700, 60),
    (1000, 150, 100),
]

for x, y, radius in glow_positions:
    # Draw glow effect with multiple circles
    for r in range(radius, 0, 5):
        alpha = int(100 * (1 - r / radius))
        draw.ellipse([(x-r, y-r), (x+r, y+r)], outline=(255, 100, 200, alpha), width=2)
    
    # Draw core
    draw.ellipse([(x-radius//3, y-radius//3), (x+radius//3, y+radius//3)], fill=(255, 150, 255, 200))

# Add motion lines (speed effect)
motion_lines = [
    (100, 400, 300, 380, (0, 255, 200, 100)),
    (700, 250, 900, 240, (255, 0, 100, 80)),
    (400, 700, 600, 690, (100, 200, 255, 90)),
]

for x1, y1, x2, y2, color in motion_lines:
    draw.line([(x1, y1), (x2, y2)], fill=color, width=3)

# Apply blur for polished look
img = img.filter(ImageFilter.GaussianBlur(radius=2))

# Save the image
output_path = 'backend/assets/gaming_bg.png'
img.save(output_path)
print(f"[+] Gaming background generated: {output_path}")
print(f"Image size: {width}x{height}px")
print(f"Style: Cyberpunk gaming with neon grid, glowing orbs, and motion effects")
