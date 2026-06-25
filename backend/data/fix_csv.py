import csv

input_path = r'c:\Users\kiran\OneDrive\Desktop\tkinter\backend\data\game_dataset.csv'
output_path = r'c:\Users\kiran\OneDrive\Desktop\tkinter\backend\data\game_dataset_fixed.csv'

with open(input_path, 'r', encoding='utf-8') as f:
    lines = f.readlines()

header = lines[0].strip().split(',')
fixed_lines = [lines[0]]

for line in lines[1:]:
    parts = line.strip().split(',')
    if len(parts) > 9:
        # Re-merge the description fields (from index 7 to len(parts)-2)
        mood = parts[0]
        age = parts[1]
        name = parts[2]
        genre = parts[3]
        energy = parts[4]
        social = parts[5]
        time = parts[6]
        desc = ",".join(parts[7:-1])
        link = parts[-1]
        
        # Quote the description to be safe
        new_line = f'{mood},{age},{name},{genre},{energy},{social},{time},"{desc}",{link}\n'
        fixed_lines.append(new_line)
    else:
        fixed_lines.append(line)

with open(output_path, 'w', encoding='utf-8') as f:
    f.writelines(fixed_lines)

print(f"Fixed {len(fixed_lines)} lines.")
