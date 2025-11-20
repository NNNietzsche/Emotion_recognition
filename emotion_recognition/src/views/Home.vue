<template>
  <div class="home">
    <el-card class="main-card" shadow="hover">
      <template #header>
        <div class="card-header">
          <span class="card-title">Speech Emotion Analysis</span>
          <span class="card-subtitle">Tell Us Your Mood，Let Music Heal Your Soul</span>
        </div>
      </template>
      
      <div class="content">
        <!-- Recording Area -->
        <div class="record-section">
          <div class="record-controls">
            <el-button 
              type="primary" 
              size="large"
              :icon="isRecording ? 'VideoPause' : 'Microphone'"
              @click="toggleRecording"
              :loading="isProcessing"
              class="record-button"
            >
              {{ isRecording ? 'Stop Recording' : 'Start Recording' }}
            </el-button>
            
            <el-button 
              v-if="audioBlob"
              type="success" 
              size="large"
              icon="CaretRight"
              @click="playRecording"
              class="play-button"
            >
              Play Recording
            </el-button>
          </div>
          
          <div v-if="isRecording" class="recording-indicator">
            <el-progress 
              :percentage="recordingProgress" 
              :stroke-width="8"
              status="warning"
            />
            <p class="recording-text">Recording in Progress... {{ recordingTime }}s</p>
          </div>
          
          <div class="upload-section">
            <el-divider>or</el-divider>
            <el-upload
              ref="upload"
              :auto-upload="false"
              :on-change="handleFileChange"
              :show-file-list="false"
              accept="audio/*"
              drag
            >
              <el-icon class="el-icon--upload"><upload-filled /></el-icon>
              <div class="el-upload__text">
                Drag and Drop Audio File Here，or<em>Click to Upload</em>
              </div>
              <template #tip>
                <div class="el-upload__tip">
                  Supported wav/mp3/m4a/flac Format，File Size Limit10MB
                </div>
              </template>
            </el-upload>
          </div>
        </div>
        
        <!-- Analyze Button -->
        <div class="analyze-section">
          <el-button 
            type="primary" 
            size="large"
            @click="analyzeEmotion"
            :disabled="!audioBlob && !uploadedFile"
            :loading="isAnalyzing"
            class="analyze-button"
          >
            <el-icon><TrendCharts /></el-icon>
            Analyze Emotion and Recommend Music
          </el-button>
        </div>
      </div>
    </el-card>
    
    <!-- Emotion Analysis Result -->
    <el-card v-if="emotionResult" class="result-card" shadow="hover">
      <template #header>
        <div class="result-header">
          <span class="result-title">Emotion Analysis Result</span>
        </div>
      </template>
      
      <div class="emotion-display">
        <div class="emotion-main">
          <div class="emotion-icon">
            {{ getEmotionIcon(emotionResult.emotion) }}
          </div>
          <div class="emotion-info">
            <h3 class="emotion-name">{{ getEmotionName(emotionResult.emotion) }}</h3>
            <p class="emotion-confidence">
              Confidence: {{ (emotionResult.confidence * 100).toFixed(1) }}%
            </p>
          </div>
        </div>
        
        <div class="emotion-probabilities">
          <h4>Probability Distribution of Emotions</h4>
          <div class="probability-bars">
            <div 
              v-for="(prob, emotion) in emotionResult.probabilities" 
              :key="emotion"
              class="probability-item"
            >
              <span class="emotion-label">{{ getEmotionName(emotion) }}</span>
              <el-progress 
                :percentage="prob * 100" 
                :stroke-width="12"
                :color="getEmotionColor(emotion)"
              />
            </div>
          </div>
        </div>
      </div>
    </el-card>
    
    <!-- Music Recommendation List -->
    <el-card v-if="recommendations.length > 0" class="music-card" shadow="hover">
      <template #header>
        <div class="music-header">
          <span class="music-title">
            <el-icon><Headphone /></el-icon>
            Music Recommended for You
          </span>
          <span class="music-subtitle">
            Based on Your {{ getEmotionName(emotionResult.emotion) }} Emotion-Based Recommendation
          </span>
        </div>
      </template>
      
      <div class="music-list">
        <div 
          v-for="(song, index) in recommendations" 
          :key="song.id"
          class="music-item"
          @click="playSong(song, index)"
        >
          <div class="music-info">
            <div class="music-cover">
              <el-avatar 
                :size="60" 
                :src="song.cover_url" 
                :icon="UserFilled"
                fit="cover"
              />
              <div class="play-overlay">
                <el-icon><CaretRight /></el-icon>
              </div>
            </div>
            <div class="music-details">
              <h4 class="song-title">{{ song.title }}</h4>
              <p class="song-artist">{{ song.artist }}</p>
              <p class="song-genre">{{ song.genre }}</p>
            </div>
          </div>
          
          <div class="music-actions">
            <el-button 
              type="text" 
              @click.stop="likeSong(song, index)"
              :class="{ 'liked': song.liked }"
            >
              <el-icon><Star /></el-icon>
            </el-button>
            <el-button 
              type="text"
              @click.stop="openSpotify(song)"
              v-if="song.spotify_url"
            >
              <el-icon><Link /></el-icon>
            </el-button>
          </div>
        </div>
      </div>
    </el-card>
    
    <!-- Music Player -->
    <div v-if="currentSong" class="music-player">
      <div class="player-content">
        <div class="player-info">
          <el-avatar 
            :size="50" 
            :src="currentSong.cover_url" 
            :icon="UserFilled"
          />
          <div class="player-details">
            <p class="player-title">{{ currentSong.title }}</p>
            <p class="player-artist">{{ currentSong.artist }}</p>
          </div>
        </div>
        
        <div class="player-controls">
          <el-button type="text" @click="previousSong">
            <el-icon><DArrowLeft /></el-icon>
          </el-button>
          <el-button type="primary" @click="togglePlay" circle>
            <el-icon>{{ isPlaying ? 'VideoPause' : 'CaretRight' }}</el-icon>
          </el-button>
          <el-button type="text" @click="nextSong">
            <el-icon><DArrowRight /></el-icon>
          </el-button>
        </div>
        
        <div class="player-progress">
          <span>{{ formatTime(currentTime) }}</span>
          <el-slider 
            v-model="currentTime" 
            :max="duration"
            @change="seekTo"
            class="progress-slider"
          />
          <span>{{ formatTime(duration) }}</span>
        </div>
      </div>
    </div>
  </div>
</template>

<script>
import { ref, onMounted, onUnmounted } from 'vue'
import axios from 'axios'

export default {
  name: 'Home',
  setup() {
    const isRecording = ref(false)
    const isProcessing = ref(false)
    const isAnalyzing = ref(false)
    const audioBlob = ref(null)
    const uploadedFile = ref(null)
    const emotionResult = ref(null)
    const recommendations = ref([])
    const currentSong = ref(null)
    const currentSongIndex = ref(0)
    const isPlaying = ref(false)
    const currentTime = ref(0)
    const duration = ref(0)
    const recordingTime = ref(0)
    const recordingProgress = ref(0)
    
    let mediaRecorder = null
    let audioContext = null
    let audioPlayer = null
    let recordingInterval = null
    
    const emotionNames = {
      'angry': 'Anger',
      'disgust': 'Disgust',
      'fear': 'Fear',
      'happy': 'Happiness',
      'neutral': 'Calm',
      'sad': 'Sadness',
      'surprise': 'Surprise'
    }
    
    const emotionIcons = {
      'angry': '😠',
      'disgust': '🤢',
      'fear': '😨',
      'happy': '😊',
      'neutral': '😐',
      'sad': '😢',
      'surprise': '😲'
    }
    
    const emotionColors = {
      'angry': '#ff4757',
      'disgust': '#2ed573',
      'fear': '#5352ed',
      'happy': '#ffa502',
      'neutral': '#747d8c',
      'sad': '#3742fa',
      'surprise': '#ff6b81'
    }
    
    const startRecording = async () => {
      try {
        const stream = await navigator.mediaDevices.getUserMedia({ audio: true })
        mediaRecorder = new MediaRecorder(stream)
        
        const audioChunks = []
        mediaRecorder.ondataavailable = event => {
          audioChunks.push(event.data)
        }
        
        mediaRecorder.onstop = () => {
          audioBlob.value = new Blob(audioChunks, { type: 'audio/wav' })
          stream.getTracks().forEach(track => track.stop())
        }
        
        mediaRecorder.start()
        isRecording.value = true
        recordingTime.value = 0
        recordingProgress.value = 0
        
        recordingInterval = setInterval(() => {
          recordingTime.value += 0.1
          recordingProgress.value = (recordingTime.value / 10) * 100
          
          if (recordingTime.value >= 10) {
            stopRecording()
          }
        }, 100)
        
      } catch (error) {
        console.error('Recording Failed:', error)
        ElMessage.error('Microphone Access Denied，Please Check Permission Settings')
      }
    }
    
    const stopRecording = () => {
      if (mediaRecorder && isRecording.value) {
        mediaRecorder.stop()
        isRecording.value = false
        clearInterval(recordingInterval)
      }
    }
    
    const toggleRecording = () => {
      if (isRecording.value) {
        stopRecording()
      } else {
        startRecording()
      }
    }
    
    const playRecording = () => {
      if (audioBlob.value) {
        const url = URL.createObjectURL(audioBlob.value)
        const audio = new Audio(url)
        audio.play()
      }
    }
    
    const handleFileChange = (file) => {
      uploadedFile.value = file
      audioBlob.value = null
    }
    
    const analyzeEmotion = async () => {
      const file = audioBlob.value || uploadedFile.value?.raw
      if (!file) {
        ElMessage.warning('Please Record or Upload Audio First')
        return
      }
      
      isAnalyzing.value = true
      
      try {
        const formData = new FormData()
        formData.append('audio_file', file)
        
        const response = await axios.post('/api/recommendations', formData, {
          headers: {
            'Content-Type': 'multipart/form-data'
          }
        })
        
        emotionResult.value = {
          emotion: response.data.emotion,
          confidence: response.data.confidence,
          probabilities: response.data.probabilities || {}
        }
        
        recommendations.value = response.data.songs || []
        
        ElMessage.success('Analysis Complete！Recommended Relevant Music for You')
        
      } catch (error) {
        console.error('Analysis Failed:', error)
        ElMessage.error('Analysis Failed，Please Try Again')
      } finally {
        isAnalyzing.value = false
      }
    }
    
    const playSong = (song, index) => {
      currentSong.value = song
      currentSongIndex.value = index
      
      if (audioPlayer) {
        audioPlayer.pause()
      }
      
      // This Should Be Real AudioURL，Use Sample NowURL
      const audioUrl = song.spotify_url || 'https://www.soundjay.com/misc/sounds/bell-ringing-05.wav'
      audioPlayer = new Audio(audioUrl)
      
      audioPlayer.onloadedmetadata = () => {
        duration.value = audioPlayer.duration
      }
      
      audioPlayer.ontimeupdate = () => {
        currentTime.value = audioPlayer.currentTime
      }
      
      audioPlayer.onended = () => {
        nextSong()
      }
      
      audioPlayer.play()
      isPlaying.value = true
    }
    
    const togglePlay = () => {
      if (audioPlayer) {
        if (isPlaying.value) {
          audioPlayer.pause()
        } else {
          audioPlayer.play()
        }
        isPlaying.value = !isPlaying.value
      }
    }
    
    const previousSong = () => {
      const newIndex = currentSongIndex.value > 0 ? currentSongIndex.value - 1 : recommendations.value.length - 1
      playSong(recommendations.value[newIndex], newIndex)
    }
    
    const nextSong = () => {
      const newIndex = currentSongIndex.value < recommendations.value.length - 1 ? currentSongIndex.value + 1 : 0
      playSong(recommendations.value[newIndex], newIndex)
    }
    
    const seekTo = (value) => {
      if (audioPlayer) {
        audioPlayer.currentTime = value
      }
    }
    
    const likeSong = (song, index) => {
      song.liked = !song.liked
      recommendations.value[index] = { ...song }
    }
    
    const openSpotify = (song) => {
      if (song.spotify_url) {
        window.open(song.spotify_url, '_blank')
      }
    }
    
    const getEmotionName = (emotion) => emotionNames[emotion] || emotion
    const getEmotionIcon = (emotion) => emotionIcons[emotion] || '❓'
    const getEmotionColor = (emotion) => emotionColors[emotion] || '#666'
    
    const formatTime = (seconds) => {
      const mins = Math.floor(seconds / 60)
      const secs = Math.floor(seconds % 60)
      return `${mins}:${secs.toString().padStart(2, '0')}`
    }
    
    onUnmounted(() => {
      if (audioPlayer) {
        audioPlayer.pause()
      }
      if (recordingInterval) {
        clearInterval(recordingInterval)
      }
    })
    
    return {
      isRecording,
      isProcessing,
      isAnalyzing,
      audioBlob,
      uploadedFile,
      emotionResult,
      recommendations,
      currentSong,
      isPlaying,
      currentTime,
      duration,
      recordingTime,
      recordingProgress,
      toggleRecording,
      playRecording,
      handleFileChange,
      analyzeEmotion,
      playSong,
      togglePlay,
      previousSong,
      nextSong,
      seekTo,
      likeSong,
      openSpotify,
      getEmotionName,
      getEmotionIcon,
      getEmotionColor,
      formatTime
    }
  }
}
</script>

<style scoped>
.home {
  display: flex;
  flex-direction: column;
  gap: 20px;
}

.main-card, .result-card, .music-card {
  background: rgba(255, 255, 255, 0.95);
  backdrop-filter: blur(10px);
  border-radius: 20px;
  border: 1px solid rgba(255, 255, 255, 0.2);
}

.card-header {
  text-align: center;
}

.card-title {
  font-size: 24px;
  font-weight: bold;
  color: #333;
  display: block;
  margin-bottom: 8px;
}

.card-subtitle {
  color: #666;
  font-size: 14px;
}

.record-section {
  text-align: center;
  padding: 40px 20px;
}

.record-controls {
  display: flex;
  justify-content: center;
  gap: 20px;
  margin-bottom: 30px;
}

.record-button {
  height: 60px;
  padding: 0 40px;
  font-size: 18px;
  border-radius: 30px;
}

.play-button {
  height: 60px;
  padding: 0 30px;
  border-radius: 30px;
}

.recording-indicator {
  max-width: 400px;
  margin: 0 auto;
}

.recording-text {
  margin-top: 10px;
  color: #e67e22;
  font-weight: bold;
}

.upload-section {
  margin-top: 40px;
}

.analyze-section {
  text-align: center;
  padding: 20px;
}

.analyze-button {
  height: 50px;
  padding: 0 40px;
  font-size: 16px;
  border-radius: 25px;
}

.emotion-display {
  display: grid;
  grid-template-columns: 1fr 2fr;
  gap: 40px;
  padding: 20px 0;
}

.emotion-main {
  display: flex;
  align-items: center;
  gap: 20px;
}

.emotion-icon {
  font-size: 80px;
}

.emotion-name {
  font-size: 28px;
  margin: 0 0 8px 0;
  color: #333;
}

.emotion-confidence {
  font-size: 16px;
  color: #666;
  margin: 0;
}

.probability-bars {
  display: flex;
  flex-direction: column;
  gap: 12px;
}

.probability-item {
  display: flex;
  align-items: center;
  gap: 12px;
}

.emotion-label {
  min-width: 60px;
  font-size: 14px;
  color: #666;
}

.music-list {
  display: flex;
  flex-direction: column;
  gap: 16px;
}

.music-item {
  display: flex;
  justify-content: space-between;
  align-items: center;
  padding: 16px;
  border-radius: 12px;
  background: rgba(255, 255, 255, 0.5);
  transition: all 0.3s ease;
  cursor: pointer;
}

.music-item:hover {
  background: rgba(255, 255, 255, 0.8);
  transform: translateY(-2px);
}

.music-info {
  display: flex;
  align-items: center;
  gap: 16px;
}

.music-cover {
  position: relative;
}

.play-overlay {
  position: absolute;
  top: 0;
  left: 0;
  right: 0;
  bottom: 0;
  background: rgba(0, 0, 0, 0.6);
  display: flex;
  align-items: center;
  justify-content: center;
  border-radius: 50%;
  opacity: 0;
  transition: opacity 0.3s ease;
  color: white;
  font-size: 20px;
}

.music-item:hover .play-overlay {
  opacity: 1;
}

.song-title {
  margin: 0 0 4px 0;
  font-size: 16px;
  color: #333;
}

.song-artist {
  margin: 0 0 4px 0;
  font-size: 14px;
  color: #666;
}

.song-genre {
  margin: 0;
  font-size: 12px;
  color: #999;
}

.music-actions {
  display: flex;
  gap: 8px;
}

.liked {
  color: #f39c12 !important;
}

.music-player {
  position: fixed;
  bottom: 0;
  left: 0;
  right: 0;
  background: rgba(255, 255, 255, 0.95);
  backdrop-filter: blur(10px);
  border-top: 1px solid rgba(255, 255, 255, 0.2);
  padding: 16px;
  z-index: 1000;
}

.player-content {
  max-width: 1200px;
  margin: 0 auto;
  display: grid;
  grid-template-columns: 1fr auto 2fr;
  gap: 20px;
  align-items: center;
}

.player-info {
  display: flex;
  align-items: center;
  gap: 12px;
}

.player-title {
  margin: 0 0 4px 0;
  font-weight: bold;
  color: #333;
}

.player-artist {
  margin: 0;
  color: #666;
  font-size: 14px;
}

.player-controls {
  display: flex;
  align-items: center;
  gap: 12px;
}

.player-progress {
  display: flex;
  align-items: center;
  gap: 12px;
}

.progress-slider {
  flex: 1;
}

@media (max-width: 768px) {
  .emotion-display {
    grid-template-columns: 1fr;
    gap: 20px;
  }
  
  .player-content {
    grid-template-columns: 1fr;
    gap: 12px;
    text-align: center;
  }
  
  .record-controls {
    flex-direction: column;
    align-items: center;
  }
}
</style>