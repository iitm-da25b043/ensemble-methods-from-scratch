import os

def find_files_by_extension(directory, extension):
    """
    Recursively searches a directory for files matching a given extension.
    
    Parameters:
        directory (str): Path to the root directory to search.
        extension (str): Target extension (e.g., '.csv' or 'csv').
        
    Returns:
        list of str: List of file paths matching the extension.
    """
    # add . at the start of extension  
    if not extension.startswith('.'):
        pass

    # have an emptylist of matched files
    matched_files = None

    # Base case check: if valid directory path doesn't exist, return empty
    #if not os.path.exists(__________):
    #    return None 

    # walk through the entries in directory,
    for entry in os.listdir(directory):
        full_path = None
        
        # Base step: match file extensions
        if os.path.isfile(full_path):
            pass
                
        # Recursive step: delve into subdirectories
        #elif os.path._________(______):
        #    matched_files.extend(____________________________)
            
    return matched_files