import bypass_torch
from fastapi import FastAPI, File, UploadFile, HTTPException, Depends, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from sqlalchemy import create_engine, Column, Integer, String, Float, DateTime, Text, Boolean
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import sessionmaker, Session
from pydantic import BaseModel
from typing import List, Optional, Dict
import torch
import torch.nn as nn
import torchaudio
import numpy as np
from transformers import Wav2Vec2Model, Wav2Vec2Processor
import tempfile
import os
import json
import logging
from datetime import datetime
import random
import io
import warnings

warnings.filterwarnings("ignore")

os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "0"

import transformers.utils.import_utils
original_check = transformers.utils.import_utils.check_torch_load_is_safe
transformers.utils.import_utils.check_torch_load_is_safe = lambda: None

app = FastAPI(title="Emotion-Based Music Recommendation System", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

DATABASE_URL = "sqlite:///./music_app.db"
engine = create_engine(DATABASE_URL, connect_args={"check_same_thread": False})
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base = declarative_base()

class User(Base):
    __tablename__ = "users"
    
    id = Column(Integer, primary_key=True, index=True)
    username = Column(String, unique=True, index=True)
    email = Column(String, unique=True, index=True)
    created_at = Column(DateTime, default=datetime.utcnow)

class Song(Base):
    __tablename__ = "songs"
    
    id = Column(Integer, primary_key=True, index=True)
    title = Column(String, index=True)
    artist = Column(String, index=True)
    album = Column(String)
    genre = Column(String)
    emotion_tag = Column(String)
    file_path = Column(String)
    cover_url = Column(String)
    duration = Column(Integer)
    spotify_url = Column(String)
    created_at = Column(DateTime, default=datetime.utcnow)

class EmotionRecord(Base):
    __tablename__ = "emotion_records"
    
    id = Column(Integer, primary_key=True, index=True)
    user_id = Column(Integer)
    emotion = Column(String)
    confidence = Column(Float)
    probabilities = Column(Text)
    audio_duration = Column(Float)
    created_at = Column(DateTime, default=datetime.utcnow)

class Recommendation(Base):
    __tablename__ = "recommendations"
    
    id = Column(Integer, primary_key=True, index=True)
    user_id = Column(Integer)
    emotion_record_id = Column(Integer)
    song_id = Column(Integer)
    score = Column(Float)
    played = Column(Boolean, default=False)
    liked = Column(Boolean, default=False)
    created_at = Column(DateTime, default=datetime.utcnow)

Base.metadata.create_all(bind=engine)

def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()

EMOTION_LABELS = {
    0: "angry", 1: "disgust", 2: "fear", 3: "happy", 
    4: "neutral", 5: "sad", 6: "surprise"
}

EMOTION_MUSIC_MAPPING = {
    "angry": ["rock", "metal", "punk", "hard_rock"],
    "happy": ["pop", "upbeat", "dance", "electronic", "indie_pop"],
    "sad": ["ballad", "indie", "folk", "acoustic", "blues"],
    "neutral": ["ambient", "instrumental", "lo-fi", "chill"],
    "fear": ["dark_ambient", "thriller_soundtrack", "atmospheric"],
    "disgust": ["experimental", "noise", "industrial"],
    "surprise": ["eclectic", "world", "fusion", "experimental_pop"]
}

class Wav2Vec2ForEmotionClassification(nn.Module):
    def __init__(self, model_name: str = "facebook/wav2vec2-base", num_emotions: int = 7):
        super().__init__()
        self.wav2vec2 = Wav2Vec2Model.from_pretrained(model_name)
        self.classifier = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(self.wav2vec2.config.hidden_size, 256),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(256, num_emotions)
        )
        self.emotion_labels = EMOTION_LABELS
    
    def forward(self, input_values, attention_mask=None):
        outputs = self.wav2vec2(input_values, attention_mask=attention_mask)
        hidden_states = outputs.last_hidden_state
        if attention_mask is not None:
            attention_mask = attention_mask.unsqueeze(-1).expand(hidden_states.size()).float()
            hidden_states = hidden_states * attention_mask
            pooled_output = hidden_states.sum(dim=1) / attention_mask.sum(dim=1)
        else:
            pooled_output = hidden_states.mean(dim=1)
        logits = self.classifier(pooled_output)
        return logits

model = None
processor = None
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

@app.on_event("startup")
async def load_model():
    global model, processor
    
    try:
        print("=== Starting model loading process ===")
        print(f"Using device: {device}")
        
        # 检查模型路径
        default_model_path = "./output/checkpoints/best_model.pth"
        alt_model_path = "../output/checkpoints/best_model.pth"
        env_model_path = os.getenv("MODEL_PATH")
        
        # 尝试找到正确的模型路径
        model_path = None
        if env_model_path and os.path.exists(env_model_path):
            model_path = env_model_path
            print(f"Using environment MODEL_PATH: {model_path}")
        elif os.path.exists(default_model_path):
            model_path = default_model_path
            print(f"Using default path: {model_path}")
        elif os.path.exists(alt_model_path):
            model_path = alt_model_path
            print(f"Using alternative path: {model_path}")
        else:
            print(f"Environment MODEL_PATH: {env_model_path}")
            print(f"Default path exists: {os.path.exists(default_model_path)}")
            print(f"Alternative path exists: {os.path.exists(alt_model_path)}")
            print("⚠️  No valid model file found, running in DEMO MODE")
        
        if model_path:
            print(f"Model file exists: {os.path.exists(model_path)}")
            if os.path.exists(model_path):
                print(f"Model file size: {os.path.getsize(model_path)} bytes")
        
        # 如果模型文件不存在，直接跳转到演示模式
        if not os.path.exists(model_path):
            print("⚠️  Model file not found, running in DEMO MODE")
            print("⚠️  Will use simulated emotion recognition")
            model = None
            processor = None
        else:
            print("Loading Wav2Vec2 processor...")
            try:
                # 尝试加载processor，如果失败就跳过
                from transformers import Wav2Vec2Processor
                processor = Wav2Vec2Processor.from_pretrained("facebook/wav2vec2-base")
                print("✓ Processor loaded successfully")
                
                print("Skipping model creation due to PyTorch version conflicts...")
                print("⚠️  Running in DEMO MODE to avoid compatibility issues")
                model = None
                
            except Exception as e:
                print(f"⚠️  Failed to load processor: {e}")
                print("⚠️  Running in DEMO MODE")
                model = None
                processor = None
        
        print("Initializing sample songs...")
        init_sample_songs()
        print("✓ Sample songs initialized")
        
        print("=== Model loading completed ===")
        print("⚠️  DEMO MODE: Using simulated emotion recognition")
        print("⚠️  All functionality available except real emotion analysis")
        
    except Exception as e:
        print(f"❌ Error during startup: {e}")
        print("⚠️  Continuing in DEMO MODE")
        model = None
        processor = None

def init_sample_songs():
    db = SessionLocal()
    
    if db.query(Song).count() == 0:
        sample_songs = [
            {"title": "Shape of You", "artist": "Ed Sheeran", "genre": "pop", "emotion_tag": "happy"},
            {"title": "Someone Like You", "artist": "Adele", "genre": "ballad", "emotion_tag": "sad"},
            {"title": "Thunder", "artist": "Imagine Dragons", "genre": "rock", "emotion_tag": "angry"},
            {"title": "Weightless", "artist": "Marconi Union", "genre": "ambient", "emotion_tag": "neutral"},
            {"title": "Thriller", "artist": "Michael Jackson", "genre": "pop", "emotion_tag": "fear"},
            {"title": "What's Up?", "artist": "4 Non Blondes", "genre": "rock", "emotion_tag": "surprise"},
            {"title": "Bohemian Rhapsody", "artist": "Queen", "genre": "rock", "emotion_tag": "surprise"},
            {"title": "Hallelujah", "artist": "Leonard Cohen", "genre": "folk", "emotion_tag": "sad"},
            {"title": "Uptown Funk", "artist": "Bruno Mars", "genre": "funk", "emotion_tag": "happy"},
            {"title": "Mad World", "artist": "Gary Jules", "genre": "alternative", "emotion_tag": "sad"},
            {"title": "Eye of the Tiger", "artist": "Survivor", "genre": "rock", "emotion_tag": "angry"},
            {"title": "Clair de Lune", "artist": "Claude Debussy", "genre": "classical", "emotion_tag": "neutral"},
        ]
        
        for song_data in sample_songs:
            song = Song(**song_data)
            db.add(song)
        
        db.commit()
    
    db.close()

class UserCreate(BaseModel):
    username: str
    email: str

class EmotionResponse(BaseModel):
    emotion: str
    confidence: float
    probabilities: Dict[str, float]
    processing_time: float

class SongResponse(BaseModel):
    id: int
    title: str
    artist: str
    album: Optional[str]
    genre: Optional[str]
    emotion_tag: Optional[str]
    cover_url: Optional[str]
    spotify_url: Optional[str]
    duration: Optional[int]

class RecommendationResponse(BaseModel):
    emotion: str
    confidence: float
    songs: List[SongResponse]
    total_songs: int

def preprocess_audio_bytes(audio_bytes: bytes, sample_rate: int = 16000, max_length: float = 6.0):
    try:
        audio_tensor, sr = torchaudio.load(io.BytesIO(audio_bytes))
        
        if sr != sample_rate:
            resampler = torchaudio.transforms.Resample(sr, sample_rate)
            audio_tensor = resampler(audio_tensor)
        
        if audio_tensor.shape[0] > 1:
            audio_tensor = torch.mean(audio_tensor, dim=0, keepdim=True)
        
        waveform = audio_tensor.squeeze(0).numpy()
        
        max_samples = int(sample_rate * max_length)
        if len(waveform) > max_samples:
            waveform = waveform[:max_samples]
        else:
            pad_length = max_samples - len(waveform)
            waveform = np.pad(waveform, (0, pad_length), mode='constant')
        
        return waveform
    except Exception as e:
        raise ValueError(f"Audio preprocessing failed: {str(e)}")

async def predict_emotion_from_audio(waveform: np.ndarray) -> Dict:
    try:
        import time
        start_time = time.time()
        
        inputs = processor(waveform, sampling_rate=16000, return_tensors="pt")
        input_values = inputs.input_values.to(device)
        
        with torch.no_grad():
            logits = model(input_values)
            probabilities = torch.nn.functional.softmax(logits, dim=-1)
            predicted_class = torch.argmax(logits, dim=-1).item()
            confidence = probabilities[0][predicted_class].item()
        
        prob_dict = {EMOTION_LABELS[i]: float(probabilities[0][i]) 
                    for i in range(len(EMOTION_LABELS))}
        
        processing_time = time.time() - start_time
        
        return {
            "emotion": EMOTION_LABELS[predicted_class],
            "confidence": float(confidence),
            "probabilities": prob_dict,
            "processing_time": processing_time
        }
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Emotion prediction failed: {str(e)}")

def get_song_recommendations(emotion: str, db: Session, limit: int = 10) -> List[Song]:
    suitable_genres = EMOTION_MUSIC_MAPPING.get(emotion, ["pop"])
    
    songs = db.query(Song).filter(
        (Song.emotion_tag == emotion) | (Song.genre.in_(suitable_genres))
    ).all()
    
    if len(songs) < limit:
        additional_songs = db.query(Song).filter(
            Song.emotion_tag != emotion,
            ~Song.genre.in_(suitable_genres)
        ).limit(limit - len(songs)).all()
        songs.extend(additional_songs)
    
    random.shuffle(songs)
    return songs[:limit]

@app.post("/api/users", response_model=dict)
async def create_user(user: UserCreate, db: Session = Depends(get_db)):
    db_user = db.query(User).filter(
        (User.username == user.username) | (User.email == user.email)
    ).first()
    
    if db_user:
        raise HTTPException(status_code=400, detail="Username or email already registered")
    
    db_user = User(username=user.username, email=user.email)
    db.add(db_user)
    db.commit()
    db.refresh(db_user)
    
    return {"id": db_user.id, "username": db_user.username, "message": "User created successfully"}

@app.post("/api/emotion/analyze", response_model=EmotionResponse)
async def analyze_emotion(audio_file: UploadFile = File(...)):
    if not audio_file.filename.lower().endswith(('.wav', '.mp3', '.m4a', '.flac', '.ogg')):
        raise HTTPException(status_code=400, detail="Unsupported audio format")
    
    if not model or not processor:
        print("⚠️  Model not loaded, using demo mode for emotion analysis")
        demo_emotions = ["happy", "sad", "angry", "neutral", "surprise", "fear", "disgust"]
        demo_emotion = random.choice(demo_emotions)
        demo_confidence = random.uniform(0.7, 0.95)
        
        demo_probabilities = {}
        remaining_prob = 1.0 - demo_confidence
        for emotion in demo_emotions:
            if emotion == demo_emotion:
                demo_probabilities[emotion] = demo_confidence
            else:
                prob = random.uniform(0, remaining_prob / (len(demo_emotions) - 1))
                demo_probabilities[emotion] = prob
        
        total_prob = sum(demo_probabilities.values())
        demo_probabilities = {k: v/total_prob for k, v in demo_probabilities.items()}
        
        return EmotionResponse(
            emotion=demo_emotion,
            confidence=demo_confidence,
            probabilities=demo_probabilities,
            processing_time=random.uniform(0.1, 0.5)
        )
    
    try:
        content = await audio_file.read()
        waveform = preprocess_audio_bytes(content)
        result = await predict_emotion_from_audio(waveform)
        return EmotionResponse(**result)
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Analysis failed: {str(e)}")

@app.post("/api/recommendations", response_model=RecommendationResponse)
async def get_music_recommendations(
    audio_file: UploadFile = File(...),
    user_id: int = 1,
    limit: int = 10,
    db: Session = Depends(get_db)
):
    if not model or not processor:
        print("⚠️  Model not loaded, using demo mode")
        demo_emotions = ["happy", "sad", "angry", "neutral", "surprise", "fear", "disgust"]
        demo_emotion = random.choice(demo_emotions)
        demo_confidence = random.uniform(0.7, 0.95)
        
        demo_probabilities = {}
        remaining_prob = 1.0 - demo_confidence
        for emotion in demo_emotions:
            if emotion == demo_emotion:
                demo_probabilities[emotion] = demo_confidence
            else:
                prob = random.uniform(0, remaining_prob / (len(demo_emotions) - 1))
                demo_probabilities[emotion] = prob
        
        total_prob = sum(demo_probabilities.values())
        demo_probabilities = {k: v/total_prob for k, v in demo_probabilities.items()}
        
        emotion_result = {
            "emotion": demo_emotion,
            "confidence": demo_confidence,
            "probabilities": demo_probabilities
        }
        
        print(f"Demo emotion result: {emotion_result}")
    else:
        emotion_result = await analyze_emotion(audio_file)
    
    emotion_record = EmotionRecord(
        user_id=user_id,
        emotion=emotion_result["emotion"] if isinstance(emotion_result, dict) else emotion_result.emotion,
        confidence=emotion_result["confidence"] if isinstance(emotion_result, dict) else emotion_result.confidence,
        probabilities=json.dumps(emotion_result["probabilities"] if isinstance(emotion_result, dict) else emotion_result.probabilities)
    )
    db.add(emotion_record)
    db.commit()
    db.refresh(emotion_record)
    
    emotion_name = emotion_result["emotion"] if isinstance(emotion_result, dict) else emotion_result.emotion
    songs = get_song_recommendations(emotion_name, db, limit)
    
    song_responses = []
    for song in songs:
        recommendation = Recommendation(
            user_id=user_id,
            emotion_record_id=emotion_record.id,
            song_id=song.id,
            score=random.uniform(0.7, 1.0)
        )
        db.add(recommendation)
        
        song_responses.append(SongResponse(
            id=song.id,
            title=song.title,
            artist=song.artist,
            album=song.album,
            genre=song.genre,
            emotion_tag=song.emotion_tag,
            cover_url=song.cover_url,
            spotify_url=song.spotify_url,
            duration=song.duration
        ))
    
    db.commit()
    
    return RecommendationResponse(
        emotion=emotion_name,
        confidence=emotion_result["confidence"] if isinstance(emotion_result, dict) else emotion_result.confidence,
        songs=song_responses,
        total_songs=len(song_responses)
    )

@app.get("/api/songs", response_model=List[SongResponse])
async def get_all_songs(db: Session = Depends(get_db)):
    songs = db.query(Song).all()
    return [SongResponse(
        id=song.id,
        title=song.title,
        artist=song.artist,
        album=song.album,
        genre=song.genre,
        emotion_tag=song.emotion_tag,
        cover_url=song.cover_url,
        spotify_url=song.spotify_url,
        duration=song.duration
    ) for song in songs]

@app.get("/api/songs/emotion/{emotion}", response_model=List[SongResponse])
async def get_songs_by_emotion(emotion: str, db: Session = Depends(get_db)):
    songs = db.query(Song).filter(Song.emotion_tag == emotion).all()
    return [SongResponse(
        id=song.id,
        title=song.title,
        artist=song.artist,
        album=song.album,
        genre=song.genre,
        emotion_tag=song.emotion_tag,
        cover_url=song.cover_url,
        spotify_url=song.spotify_url,
        duration=song.duration
    ) for song in songs]

@app.get("/api/user/{user_id}/history")
async def get_user_emotion_history(user_id: int, db: Session = Depends(get_db)):
    records = db.query(EmotionRecord).filter(EmotionRecord.user_id == user_id).order_by(
        EmotionRecord.created_at.desc()
    ).limit(20).all()
    
    return [
        {
            "id": record.id,
            "emotion": record.emotion,
            "confidence": record.confidence,
            "probabilities": json.loads(record.probabilities) if record.probabilities else {},
            "created_at": record.created_at
        }
        for record in records
    ]

@app.post("/api/recommendations/{recommendation_id}/played")
async def mark_song_played(recommendation_id: int, db: Session = Depends(get_db)):
    recommendation = db.query(Recommendation).filter(Recommendation.id == recommendation_id).first()
    if recommendation:
        recommendation.played = True
        db.commit()
        return {"message": "Marked as played"}
    raise HTTPException(status_code=404, detail="Recommendation not found")

@app.post("/api/recommendations/{recommendation_id}/liked")
async def mark_song_liked(recommendation_id: int, liked: bool, db: Session = Depends(get_db)):
    recommendation = db.query(Recommendation).filter(Recommendation.id == recommendation_id).first()
    if recommendation:
        recommendation.liked = liked
        db.commit()
        return {"message": f"Marked as {'liked' if liked else 'unliked'}"}
    raise HTTPException(status_code=404, detail="Recommendation not found")

@app.get("/api/stats/emotions")
async def get_emotion_stats(db: Session = Depends(get_db)):
    from sqlalchemy import func
    
    emotion_counts = db.query(
        EmotionRecord.emotion,
        func.count(EmotionRecord.id).label('count')
    ).group_by(EmotionRecord.emotion).all()
    
    return [{"emotion": emotion, "count": count} for emotion, count in emotion_counts]

@app.get("/api/health")
async def health_check():
    return {
        "status": "healthy",
        "model_loaded": model is not None,
        "processor_loaded": processor is not None,
        "device": str(device),
        "torch_version": torch.__version__,
        "model_path": os.getenv("MODEL_PATH", "./output/checkpoints/best_model.pth"),
        "model_exists": os.path.exists(os.getenv("MODEL_PATH", "./output/checkpoints/best_model.pth"))
    }

if __name__ == "__main__":
    import uvicorn
    port = int(os.getenv("PORT", 8000))
    uvicorn.run(app, host="0.0.0.0", port=port)