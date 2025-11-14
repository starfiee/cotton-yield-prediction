# src/webapp/predictor.py
import threading
import time
import uuid
import json
from pathlib import Path
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
from typing import Any, Dict, Optional
import math

router = APIRouter()
ROOT = Path("D:/Cotton Updated Project")
EXCEL_PATH = ROOT / "data" / "predictions_history.xlsx"
JSON_HISTORY_PATH = ROOT / "data" / "predictions_history.json"
ROOT.joinpath("data").mkdir(parents=True, exist_ok=True)

# in-memory tasks
TASKS: Dict[str, Dict[str, Any]] = {}

# Request model
class PredictRequest(BaseModel):
    polygon: Dict[str, Any]
    year: int
    sowing_date: Optional[str] = None
    harvest_date: Optional[str] = None

# small helper to convert numpy / nan to json-safe
def _sanitize(obj):
    if isinstance(obj, dict):
        return {k: _sanitize(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_sanitize(v) for v in obj]
    if isinstance(obj, (float,)) and (math.isnan(obj) or math.isinf(obj)):
        return None
    if isinstance(obj, (int, float, str, type(None))):
        return obj
    # fallback for numpy types
    try:
        import numpy as np
        if isinstance(obj, np.generic):
            return obj.item()
    except Exception:
        pass
    # anything else -> string
    try:
        return json.loads(json.dumps(obj))
    except Exception:
        return str(obj)

def append_log(task_id: str, msg: str):
    t = time.strftime("%Y-%m-%d %H:%M:%S")
    TASKS[task_id]["logs"].append(f"[{t}] {msg}")

def _worker(task_id: str, req: PredictRequest):
    try:
        TASKS[task_id].update(status="running")
        append_log(task_id, "Started prediction pipeline")

        from src.data.pipeline import run_prediction_for_polygon
        from shapely.geometry import shape
        from shapely.wkt import dumps as wkt_dumps
        import pandas as pd

        append_log(task_id, "Fetching Sentinel vegetation + NASA weather...")
        TASKS[task_id]["partial"]["fetch_status"] = "in_progress"

        # run pipeline (may raise)
        result = run_prediction_for_polygon(req.polygon, req.year)

        append_log(task_id, "Vegetation & weather fetched; features extracted.")
        TASKS[task_id]["partial"]["fetch_status"] = "done"

        append_log(task_id, "Running finalization & saving history...")
        TASKS[task_id]["partial"]["saving_history"] = "in_progress"

        # sanitize result for JSON / Excel
        sresult = _sanitize(result)

        # build row for history
        try:
            geom = shape(req.polygon)
            polygon_wkt = wkt_dumps(geom)
        except Exception:
            polygon_wkt = str(req.polygon)

        ndvi_mean = None
        veg_ts = result.get("veg_ts")
        if isinstance(veg_ts, dict) and "values" in veg_ts and veg_ts["values"]:
            vals = [v for v in veg_ts["values"] if v is not None]
            if vals:
                ndvi_mean = sum(vals) / len(vals)

        row = {
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "task_id": task_id,
            "year": req.year,
            "sowing_date": req.sowing_date,
            "harvest_date": req.harvest_date,
            "yield_prediction": sresult.get("yield_prediction"),
            "ndvi_mean": ndvi_mean,
            "polygon_wkt": polygon_wkt,
            "raw_result": json.dumps(sresult, ensure_ascii=False)
        }

        # Save to Excel (if permission error, fallback to csv)
        try:
            if EXCEL_PATH.exists():
                df = pd.read_excel(EXCEL_PATH)
                df = pd.concat([df, pd.DataFrame([row])], ignore_index=True)
            else:
                df = pd.DataFrame([row])
            df.to_excel(EXCEL_PATH, index=False)
            append_log(task_id, f"Excel saved → {EXCEL_PATH.name}")
        except PermissionError as pe:
            # fallback to CSV in same folder
            csv_path = EXCEL_PATH.with_suffix(".csv")
            try:
                if csv_path.exists():
                    df = pd.read_csv(csv_path)
                    df = pd.concat([df, pd.DataFrame([row])], ignore_index=True)
                else:
                    df = pd.DataFrame([row])
                df.to_csv(csv_path, index=False)
                append_log(task_id, f"Excel write failed (permission). Saved CSV → {csv_path.name}")
            except Exception as e:
                append_log(task_id, f"Failed saving history to CSV: {e}")
        except Exception as e:
            append_log(task_id, f"Failed saving history: {e}")

        # optional: update a small JSON history file (fast)
        try:
            hist = []
            if JSON_HISTORY_PATH.exists():
                txt = JSON_HISTORY_PATH.read_text(encoding="utf-8")
                try:
                    hist = json.loads(txt)
                except Exception:
                    hist = []
            hist.append(row)
            JSON_HISTORY_PATH.write_text(json.dumps(hist, ensure_ascii=False, indent=2), encoding="utf-8")
        except Exception as e:
            append_log(task_id, f"Failed saving json history: {e}")

        TASKS[task_id]["partial"]["saving_history"] = "done"
        TASKS[task_id]["result"] = sresult
        TASKS[task_id]["status"] = "completed"
        append_log(task_id, "Prediction completed successfully.")
    except Exception as e:
        TASKS[task_id]["status"] = "failed"
        TASKS[task_id]["result"] = {"error": str(e)}
        append_log(task_id, f"FAILED: {e}")

# API endpoints
@router.post("/predict")
async def start_predict(req: PredictRequest):
    task_id = uuid.uuid4().hex[:12]
    TASKS[task_id] = {"status": "pending", "logs": [], "result": None, "partial": {}}
    append_log(task_id, "Task created")
    th = threading.Thread(target=_worker, args=(task_id, req), daemon=True)
    th.start()
    return {"task_id": task_id}

@router.get("/predict/{task_id}")
async def get_status(task_id: str):
    if task_id not in TASKS:
        raise HTTPException(status_code=404, detail="Task not found")
    # return sanitized task (no NaN / numpy)
    task = TASKS[task_id].copy()
    task = _sanitize(task)
    return task

@router.get("/history")
async def get_history():
    if JSON_HISTORY_PATH.exists():
        try:
            return json.loads(JSON_HISTORY_PATH.read_text(encoding="utf-8"))
        except Exception:
            return {"message": "history file exists but failed to parse"}
    # if Excel exists but json doesn't, return path
    if EXCEL_PATH.exists():
        return {"excel": str(EXCEL_PATH)}
    return {"message": "No history yet."}
