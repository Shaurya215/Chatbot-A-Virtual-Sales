import json
import os
import sys

def main():
    p500_path = "dataset/products_500.json"
    p56_path = "dataset/new_products_56.json"
    out_path = "dataset/products.json"

    # Task 1 & 2: Read and validate files
    try:
        with open(p500_path, 'r', encoding='utf-8') as f:
            p500_data = json.load(f)
        with open(p56_path, 'r', encoding='utf-8') as f:
            p56_data = json.load(f)
    except Exception as e:
        print(f"Error reading JSON files: {e}")
        sys.exit(1)

    if not isinstance(p500_data, list) or not isinstance(p56_data, list):
        print("Both datasets must be lists of dictionaries.")
        sys.exit(1)

    # Basic schema validation (check keys of first element)
    if len(p500_data) > 0 and len(p56_data) > 0:
        p500_keys = set(p500_data[0].keys())
        p56_keys = set(p56_data[0].keys())
        if p500_keys != p56_keys:
            print("Schema mismatch! Fields do not match.")
            print(f"p500 keys: {p500_keys}")
            print(f"p56 keys: {p56_keys}")
            sys.exit(1)

    # Task 3-7: Merge, deduplicate, prioritizing p500
    merged_data = []
    seen_ids = set()
    seen_names = set()
    duplicates_removed_id = 0
    duplicates_removed_name = 0
    
    # Process products_500.json first
    for p in p500_data:
        pid = p.get("id")
        pname = p.get("name")
        if pid not in seen_ids and pname not in seen_names:
            merged_data.append(p)
            seen_ids.add(pid)
            seen_names.add(pname)
        else:
            if pid in seen_ids:
                duplicates_removed_id += 1
            elif pname in seen_names:
                duplicates_removed_name += 1

    # Process new_products_56.json
    for p in p56_data:
        pid = p.get("id")
        pname = p.get("name")
        if pid not in seen_ids and pname not in seen_names:
            merged_data.append(p)
            seen_ids.add(pid)
            seen_names.add(pname)
        else:
            if pid in seen_ids:
                duplicates_removed_id += 1
            elif pname in seen_names:
                duplicates_removed_name += 1

    # Task 8: Validate the final dataset
    if len(merged_data) == 0:
        print("Final dataset is empty.")
        sys.exit(1)
    
    # Task 9: Save the merged dataset
    with open(out_path, 'w', encoding='utf-8') as f:
        json.dump(merged_data, f, indent=2)

    # Task 13: Print migration summary
    print("=== MIGRATION SUMMARY ===")
    print(f"Products in products_500.json: {len(p500_data)}")
    print(f"Products in new_products_56.json: {len(p56_data)}")
    print(f"Duplicate IDs removed: {duplicates_removed_id}")
    print(f"Duplicate names removed: {duplicates_removed_name}")
    print(f"Final merged product count: {len(merged_data)}")
    print("Validation status: SUCCESS")

if __name__ == "__main__":
    main()
