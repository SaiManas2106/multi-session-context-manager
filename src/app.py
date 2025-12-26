from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from agent.manager import ContextManager
import os
from dotenv import load_dotenv

load_dotenv()
app = FastAPI(title='Multi-Session Context Manager Demo')

manager = ContextManager()

class InitRequest(BaseModel):
    project_root: str
    session_id: str

class AnalyzeRequest(BaseModel):
    project_root: str
    session_id: str
    task_prompt: str

@app.post('/init_session')
async def init_session(req: InitRequest):
    try:
        res = manager.initialize_session(req.project_root, req.session_id)
        return {'status': 'ok', 'result': res}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post('/analyze')
async def analyze(req: AnalyzeRequest):
    try:
        res = manager.handle_task(req.project_root, req.session_id, req.task_prompt)
        return {'status': 'ok', 'result': res}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == '__main__':
    import uvicorn
    uvicorn.run('src.app:app', host='0.0.0.0', port=8000, reload=True)
