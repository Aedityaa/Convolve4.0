"""
ResQ-Verify REST API
FastAPI interface for disaster report processing
"""

from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Optional, Dict, Any
import uvicorn
import io
from PIL import Image

from src.main import ResQVerifySystem
from src.config import API_CONFIG

# Initialize FastAPI app
app = FastAPI(
    title="ResQ-Verify API",
    description="Multimodal Disaster Intelligence & Rumor Control System",
    version="1.0.0"
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=API_CONFIG["cors_origins"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize ResQ-Verify system
system = None


# Request/Response models
class ReportRequest(BaseModel):
    text: str
    location: Optional[Dict[str, float]] = None


class ReportResponse(BaseModel):
    report_id: str
    verification: Dict[str, Any]
    clustering: Dict[str, Any]
    resources: Dict[str, Any]
    system_recommendation: str


class ClusterQuery(BaseModel):
    min_report_count: int = 2
    disaster_type: Optional[str] = None


# Startup event
@app.on_event("startup")
async def startup_event():
    """Initialize system on startup"""
    global system
    print("🚀 Starting ResQ-Verify API...")
    system = ResQVerifySystem(use_local_mode=True)
    print("✅ ResQ-Verify API ready")


# Health check
@app.get("/health")
async def health_check():
    """Health check endpoint"""
    return {
        "status": "healthy",
        "system": "ResQ-Verify",
        "version": "1.0.0"
    }


# Verify disaster report
@app.post("/verify", response_model=ReportResponse)
async def verify_report(
    text: str = Form(...),
    location_lat: Optional[float] = Form(None),
    location_lon: Optional[float] = Form(None),
    image: Optional[UploadFile] = File(None)
):
    """
    Verify a disaster report
    
    Parameters:
    - text: Report text description
    - location_lat: Optional latitude
    - location_lon: Optional longitude
    - image: Optional image file
    
    Returns:
    - Complete verification result
    """
    if system is None:
        raise HTTPException(status_code=503, detail="System not initialized")
    
    # Process location
    location = None
    if location_lat is not None and location_lon is not None:
        location = {"lat": location_lat, "lon": location_lon}
    
    # Process image
    image_data = None
    if image:
        # Read image bytes
        contents = await image.read()
        image_data = Image.open(io.BytesIO(contents))
    
    try:
        # Process report
        result = system.process_report(
            text=text,
            image_path=image_data,
            location=location
        )
        
        return result
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# Get active incidents
@app.post("/incidents")
async def get_active_incidents(query: ClusterQuery):
    """
    Get active incident clusters
    
    Parameters:
    - min_report_count: Minimum reports in cluster
    - disaster_type: Optional filter by disaster type
    
    Returns:
    - List of active incident clusters
    """
    if system is None:
        raise HTTPException(status_code=503, detail="System not initialized")
    
    try:
        clusters = system.clusterer.get_active_clusters(
            min_report_count=query.min_report_count,
            disaster_type=query.disaster_type
        )
        
        return {
            "total_clusters": len(clusters),
            "clusters": clusters
        }
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# Get cluster details
@app.get("/incidents/{cluster_id}")
async def get_cluster_details(cluster_id: str):
    """Get detailed information about a specific incident cluster"""
    if system is None:
        raise HTTPException(status_code=503, detail="System not initialized")
    
    try:
        details = system.clusterer.get_cluster_details(cluster_id)
        
        if details is None:
            raise HTTPException(status_code=404, detail="Cluster not found")
        
        return details
    
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# Get resource recommendations
@app.post("/recommend-resources")
async def recommend_resources(
    cluster_id: str = Form(...),
    description: Optional[str] = Form(None)
):
    """
    Get resource recommendations for an incident
    
    Parameters:
    - cluster_id: Incident cluster ID
    - description: Optional additional description
    
    Returns:
    - Resource recommendations with evidence
    """
    if system is None:
        raise HTTPException(status_code=503, detail="System not initialized")
    
    try:
        # Get cluster details
        cluster = system.clusterer.get_cluster_details(cluster_id)
        
        if cluster is None:
            raise HTTPException(status_code=404, detail="Cluster not found")
        
        # Generate recommendations
        incident_info = {
            **cluster,
            "description": description or cluster.get("description", "")
        }
        
        recommendations = system.recommender.recommend_resources(incident_info)
        
        return recommendations
    
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# Get system statistics
@app.get("/statistics")
async def get_statistics():
    """Get system statistics"""
    if system is None:
        raise HTTPException(status_code=503, detail="System not initialized")
    
    try:
        stats = system.get_system_statistics()
        return stats
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# Initialize system
@app.post("/initialize")
async def initialize_system():
    """Initialize database and load historical data"""
    if system is None:
        raise HTTPException(status_code=503, detail="System not initialized")
    
    try:
        system.initialize_database()
        system.load_historical_data()
        
        return {
            "status": "initialized",
            "message": "System initialized successfully"
        }
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


def start_api():
    """Start the API server"""
    uvicorn.run(
        app,
        host=API_CONFIG["host"],
        port=API_CONFIG["port"],
        log_level="info"
    )


if __name__ == "__main__":
    start_api()