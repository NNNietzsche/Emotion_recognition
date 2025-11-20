<template>
  <div id="app">
    <el-container class="app-container">
      <el-header class="app-header">
        <div class="header-content">
          <h1 class="app-title">
            <el-icon><Headphone /></el-icon>
            Mood-based Music Recommendation
          </h1>
          <div class="header-nav">
            <el-button @click="$router.push('/')" text>Home</el-button>
            <el-button @click="$router.push('/history')" text>History</el-button>
            <el-button @click="$router.push('/stats')" text>Statistics</el-button>
          </div>
        </div>
      </el-header>
      
      <el-main class="app-main">
        <router-view />
      </el-main>
    </el-container>
  </div>
</template>

<script>
export default {
  name: 'App'
}
</script>

<style>
.app-container {
  min-height: 100vh;
  background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
}

.app-header {
  background: rgba(255, 255, 255, 0.1);
  backdrop-filter: blur(10px);
  border-bottom: 1px solid rgba(255, 255, 255, 0.2);
}

.header-content {
  display: flex;
  justify-content: space-between;
  align-items: center;
  max-width: 1200px;
  margin: 0 auto;
  height: 100%;
}

.app-title {
  color: white;
  margin: 0;
  display: flex;
  align-items: center;
  gap: 12px;
}

.header-nav .el-button {
  color: white;
  font-size: 16px;
}

.app-main {
  max-width: 1200px;
  margin: 0 auto;
  padding: 20px;
}
</style>
