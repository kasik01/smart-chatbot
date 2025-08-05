import os
import glob
from config.config import TMP_DIR

def delete_temp_files():
    """Delete files from the './data/tmp' folder."""
    files = glob.glob(TMP_DIR.as_posix() + "/*")
    for f in files:
        try:
            os.remove(f)
        except:
            pass

def save_uploaded_files(uploaded_files):
    """Save uploaded files to the temporary directory."""
    error_message = ""
    if uploaded_files:
        for uploaded_file in uploaded_files:
            try:
                temp_file_path = os.path.join(TMP_DIR.as_posix(), uploaded_file.name)
                with open(temp_file_path, "wb") as temp_file:
                    temp_file.write(uploaded_file.read())
            except Exception as e:
                error_message += str(e) + "\n"
    return error_message