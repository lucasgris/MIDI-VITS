import os

prefix = 'gaps_v1/segmented_dataset/'

# Iterate over all files in the directory
for filename in os.listdir():
    if filename.endswith('.txt'):
        
        # Read the content of the file
        with open(filename, 'r') as file:
            lines = file.readlines()
        
        # Add the prefix to each line
        with open(filename, 'w') as file:
            for line in lines:
                file.write(prefix + line)