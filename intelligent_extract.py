import zipfile
import os

zip_path = 'asl_dataset.zip'
extract_path = './asl_custom_train'
max_images = 500

if not os.path.exists(extract_path):
    os.makedirs(extract_path)

letters = set("ABCDEFGHIJKLMNOPQRSTUVWXYZ")
counts = {l: 0 for l in letters}

print("Starting SUPER-OPTIMIZED (Single Pass) extraction...")

with zipfile.ZipFile(zip_path, 'r') as zip_ref:
    for file_info in zip_ref.infolist():
        filename = file_info.filename
        
        # Skip metadata and MACOSX
        if "__MACOSX" in filename:
            continue
            
        # Check if it's a Train or Test file for a letter we need
        parts = filename.split('/')
        if len(parts) >= 3:
            stype = parts[0] # Train or Test
            letter = parts[1] # A, B, etc.
            
            if stype in ["Train", "Test"] and letter in letters:
                if counts[letter] < max_images:
                    if filename.endswith('.jpg') or filename.endswith('.png'):
                        # Extract this specific file
                        zip_ref.extract(file_info, extract_path)
                        counts[letter] += 1
                        
                        if counts[letter] % 200 == 0:
                            print(f"  {letter}: {counts[letter]} images...")

print("Extraction Complete! Final Counts:")
for l, c in counts.items():
    print(f"  {l}: {c}")
