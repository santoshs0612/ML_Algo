import os
from pypdf import PdfWriter

def combine_pdfs():
    merger = PdfWriter()
    found_files = []

    # Loop through numbers 0 to 10
    for i in range(11):
        filename = f"{i}.pdf"
        
        # Check if the file exists in the current directory
        if os.path.exists(filename):
            print(f"Adding: {filename}")
            merger.append(filename)
            found_files.append(filename)
        else:
            print(f"Skipping: {filename} (not found)")

    if found_files:
        output_name = "merged_output.pdf"
        merger.write(output_name)
        merger.close()
        print(f"\nSuccess! Combined {len(found_files)} files into '{output_name}'.")
    else:
        print("\nNo matching PDF files (0.pdf to 10.pdf) were found.")

if __name__ == "__main__":
    combine_pdfs()