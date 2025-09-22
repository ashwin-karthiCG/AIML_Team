from fastapi import APIRouter, UploadFile, File, HTTPException
from typing import List
import os
import aiofiles
from datetime import datetime
from app.models import FileInfo
from typing import List, Dict, Any

router = APIRouter()

UPLOAD_DIR = "uploaded_files"
os.makedirs(UPLOAD_DIR, exist_ok=True)

# In-memory storage for file info (in production, use a database)
uploaded_files_db = {}

@router.post("/", response_model=Dict[str, List[str]])
async def upload_files(files: List[UploadFile] = File(...)):
    """Upload multiple files"""
    saved_files = []
    
    for file in files:
        # Validate file type
        if not file.filename.lower().endswith(('.pdf', '.csv')):
            raise HTTPException(status_code=400, detail=f"Unsupported file type: {file.filename}")
        
        file_path = os.path.join(UPLOAD_DIR, file.filename)
        
        # Save file
        try:
            async with aiofiles.open(file_path, 'wb') as f:
                content = await file.read()
                await f.write(content)
            
            # Store file info
            file_info = FileInfo(
                filename=file.filename,
                size=len(content),
                type=file.filename.split('.')[-1].lower(),
                upload_time=datetime.now(),
                processing_status="uploaded"
            )
            uploaded_files_db[file.filename] = file_info
            
            saved_files.append(file.filename)
            
        except Exception as e:
            raise HTTPException(status_code=500, detail=f"Error saving file {file.filename}: {str(e)}")
    
    return {"uploaded": saved_files}

@router.get("/list", response_model=List[FileInfo])
async def list_files():
    """Get list of uploaded files"""
    return list(uploaded_files_db.values())

@router.delete("/{filename}")
async def delete_file(filename: str):
    """Delete a specific file"""
    file_path = os.path.join(UPLOAD_DIR, filename)
    
    if not os.path.exists(file_path):
        raise HTTPException(status_code=404, detail="File not found")
    
    try:
        os.remove(file_path)
        if filename in uploaded_files_db:
            del uploaded_files_db[filename]
        return {"message": f"File {filename} deleted successfully"}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error deleting file: {str(e)}")

@router.get("/status/{filename}")
async def get_file_status(filename: str):
    """Get processing status of a specific file"""
    if filename not in uploaded_files_db:
        raise HTTPException(status_code=404, detail="File not found")
    
    return uploaded_files_db[filename]
