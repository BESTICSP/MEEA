import uvicorn
from fastapi import FastAPI, StreamingResponse
import json
import io
import argparse

app = FastAPI()

@app.get("/stream_json")
def stream_json_response():
    def generate():
        for i in range(3):
            data = {"index": i, "message": f"Message {i}"}
            yield json.dumps(data) + "\n"
    
    return StreamingResponse(io.TextIOWrapper(io.BytesIO("".join(generate()).encode())), media_type="application/json")


if __name__ == "__main__":
    pass
