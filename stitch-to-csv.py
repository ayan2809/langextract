import json
import csv
from typing import List, Dict, Any

def stitch_json_to_csv(json_file_path: str, csv_file_path: str):
    """
    Reads a structured JSON file, stitches headers and sub-headers together,
    and outputs a CSV file with the structured content.

    Args:
        json_file_path (str): The path to the input JSON file.
        csv_file_path (str): The path where the output CSV file will be saved.
    """
    try:
        with open(json_file_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        print(f"Successfully loaded {len(data)} objects from {json_file_path}")
    except FileNotFoundError:
        print(f"Error: The file {json_file_path} was not found.")
        return
    except json.JSONDecodeError:
        print(f"Error: Could not decode JSON from {json_file_path}.")
        return

    # A list to hold the dictionaries for each CSV row
    csv_rows: List[Dict[str, Any]] = []

    # Variables to keep track of the current header context
    current_main_header = ""
    current_sub_header = ""

    # Iterate through each content block in the JSON file
    for block in data:
        content_type = block.get("content_type", "")
        text = block.get("text", "")

        if content_type == "header":
            # A new main section has started. Update the main header and clear the sub-header.
            current_main_header = text
            current_sub_header = ""
        
        elif content_type == "sub-header":
            # A new sub-section. Update the sub-header.
            current_sub_header = text
        
        elif content_type in ["content", "supplementary"]:
            # This is the actual content we want to capture.
            # Construct the final header path.
            if current_main_header and current_sub_header:
                # Both header and sub-header are present
                stitched_header = f"{current_main_header}##{current_sub_header}"
            elif current_main_header:
                # Only a main header is present
                stitched_header = current_main_header
            else:
                # No header context (edge case)
                stitched_header = ""
            
            # Create the row for the CSV file
            csv_rows.append({
                "header": stitched_header,
                "content": text,
                "content_type": content_type
            })

    # Write the processed data to the CSV file
    if not csv_rows:
        print("No content or supplementary data found to write to CSV.")
        return

    try:
        with open(csv_file_path, 'w', newline='', encoding='utf-8') as f:
            # Define the column headers for the CSV
            fieldnames = ["header", "content", "content_type"]
            writer = csv.DictWriter(f, fieldnames=fieldnames)

            writer.writeheader()
            writer.writerows(csv_rows)
        
        print(f"Successfully created CSV file with {len(csv_rows)} rows at: {csv_file_path}")

    except IOError as e:
        print(f"Error writing to CSV file: {e}")

def main():
    """
    Main function to define file paths and run the stitching process.
    """
    # Assumes the JSON file from the previous script is in the 'extracted_content' directory
    input_json_file = "./extracted_content/parsed-total-checking-2.json"
    output_csv_file = "./stitched_content-2.csv"

    # Run the processing function
    stitch_json_to_csv(input_json_file, output_csv_file)

if __name__ == "__main__":
    main()