import csv


# Input and output file paths
input_file = "./data/X_train.csv"
output_file = "./data/X_train2.csv"

# Read the input file and process its content
with open(input_file, "r", encoding="utf-8") as infile, open(output_file, "w", encoding="utf-8") as outfile:
    for line in infile:
        updated_line = line.replace(",,", ",-1,")
        outfile.write(updated_line)

print(f"Processed CSV file saved as '{output_file}'.")
