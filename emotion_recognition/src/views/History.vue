<template>
  <div class="history">
    <el-card class="history-card" shadow="hover">
      <template #header>
        <div class="card-header">
          <span class="card-title">Emotion Analysis History</span>
        </div>
      </template>
      
      <div v-if="loading" class="loading">
        <el-skeleton :rows="5" animated />
      </div>
      
      <div v-else-if="history.length === 0" class="empty">
        <el-empty description="暂无History" />
      </div>
      
      <div v-else class="history-list">
        <div 
          v-for="record in history" 
          :key="record.id"
          class="history-item"
        >
          <div class="history-info">
            <div class="emotion-display">
              <span class="emotion-icon">{{ getEmotionIcon(record.emotion) }}</span>
              <div class="emotion-details">
                <h4 class="emotion-name">{{ getEmotionName(record.emotion) }}</h4>
                <p class="emotion-confidence">
                  Confidence: {{ (record.confidence * 100).toFixed(1) }}%
                </p>
              </div>
            </div>
            <div class="record-time">
              {{ formatDateTime(record.created_at) }}
            </div>
          </div>
          
          <el-button type="text" @click="showDetails(record)">
            View Details
          </el-button>
        </div>
      </div>
    </el-card>
    
    <!-- Details Dialog -->
    <el-dialog 
      v-model="detailVisible" 
      title="Detailed Information" 
      width="600px"
    >
      <div v-if="selectedRecord" class="detail-content">
        <div class="detail-emotion">
          <span class="detail-icon">{{ getEmotionIcon(selectedRecord.emotion) }}</span>
          <div>
            <h3>{{ getEmotionName(selectedRecord.emotion) }}</h3>
            <p>Confidence: {{ (selectedRecord.confidence * 100).toFixed(1) }}%</p>
          </div>
        </div>
        
        <div class="detail-probabilities">
          <h4>Probability Distribution of Emotions</h4>
          <div class="probability-bars">
            <div 
              v-for="(prob, emotion) in selectedRecord.probabilities" 
              :key="emotion"
              class="probability-item"
            >
              <span class="emotion-label">{{ getEmotionName(emotion) }}</span>
              <el-progress 
                :percentage="prob * 100" 
                :stroke-width="12"
                :color="getEmotionColor(emotion)"
              />
              <span class="prob-value">{{ (prob * 100).toFixed(1) }}%</span>
            </div>
          </div>
        </div>
        
        <div class="detail-time">
          <p><strong>Analysis Time:</strong> {{ formatDateTime(selectedRecord.created_at) }}</p>
        </div>
      </div>
    </el-dialog>
  </div>
</template>

<script>
import { ref, onMounted } from 'vue'
import axios from 'axios'

export default {
  name: 'History',
  setup() {
    const history = ref([])
    const loading = ref(true)
    const detailVisible = ref(false)
    const selectedRecord = ref(null)
    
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
    
    const fetchHistory = async () => {
      try {
        const response = await axios.get('/api/user/1/history')
        history.value = response.data
      } catch (error) {
        console.error('获取History失败:', error)
        ElMessage.error('获取History失败')
      } finally {
        loading.value = false
      }
    }
    
    const showDetails = (record) => {
      selectedRecord.value = record
      detailVisible.value = true
    }
    
    const getEmotionName = (emotion) => emotionNames[emotion] || emotion
    const getEmotionIcon = (emotion) => emotionIcons[emotion] || '❓'
    const getEmotionColor = (emotion) => emotionColors[emotion] || '#666'
    
    const formatDateTime = (dateString) => {
      return new Date(dateString).toLocaleString('zh-CN')
    }
    
    onMounted(() => {
      fetchHistory()
    })
    
    return {
      history,
      loading,
      detailVisible,
      selectedRecord,
      showDetails,
      getEmotionName,
      getEmotionIcon,
      getEmotionColor,
      formatDateTime
    }
  }
}
</script>

<style scoped>
.history-card {
  background: rgba(255, 255, 255, 0.95);
  backdrop-filter: blur(10px);
  border-radius: 20px;
  border: 1px solid rgba(255, 255, 255, 0.2);
}

.history-list {
  display: flex;
  flex-direction: column;
  gap: 16px;
}

.history-item {
  display: flex;
  justify-content: space-between;
  align-items: center;
  padding: 20px;
  border-radius: 12px;
  background: rgba(255, 255, 255, 0.5);
  transition: all 0.3s ease;
}

.history-item:hover {
  background: rgba(255, 255, 255, 0.8);
  transform: translateY(-2px);
}

.history-info {
  display: flex;
  align-items: center;
  gap: 20px;
}

.emotion-display {
  display: flex;
  align-items: center;
  gap: 12px;
}

.emotion-icon {
  font-size: 40px;
}

.emotion-name {
  margin: 0 0 4px 0;
  color: #333;
}

.emotion-confidence {
  margin: 0;
  color: #666;
  font-size: 14px;
}

.record-time {
  color: #999;
  font-size: 14px;
}

.detail-content {
  display: flex;
  flex-direction: column;
  gap: 24px;
}

.detail-emotion {
  display: flex;
  align-items: center;
  gap: 16px;
}

.detail-icon {
  font-size: 60px;
}

.probability-bars {
  display: flex;
  flex-direction: column;
  gap: 12px;
}

.probability-item {
  display: grid;
  grid-template-columns: 80px 1fr 60px;
  align-items: center;
  gap: 12px;
}

.emotion-label {
  font-size: 14px;
  color: #666;
}

.prob-value {
  font-size: 14px;
  color: #666;
  text-align: right;
}
</style>