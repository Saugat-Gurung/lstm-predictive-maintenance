import urllib.request
import zipfile
import os

print("Bypassing GitHub mirrors. Connecting directly to NASA Ames Research Center...")

# The official NASA Prognostics Data Repository link
nasa_url = "https://ti.arc.nasa.gov/m/project/prognostic-repository/CMAPSSData.zip"
zip_path = "CMAPSSData.zip"
extract_dir = "data"

# Create the data folder
os.makedirs(extract_dir, exist_ok=True)

try:
    print("Downloading official CMAPSS archive (this might take a few seconds)...")
    urllib.request.urlretrieve(nasa_url, zip_path)
    
    print("Download complete. Extracting files...")
    # Unzip the contents directly into our data folder
    with zipfile.ZipFile(zip_path, 'r') as zip_ref:
        zip_ref.extractall(extract_dir)
        
    print("✅ All engine data successfully extracted to the 'data' folder.")
    
    # Clean up the heavy ZIP file so it doesn't clutter your workspace
    os.remove(zip_path)
    print("🧹 Cleaned up temporary ZIP file.")

except urllib.error.URLError as e:
    print(f"Network error: {e}. NASA's server might be blocking automated requests. We may need to download it manually.")
except Exception as e:
    print(f"An unexpected error occurred: {e}")