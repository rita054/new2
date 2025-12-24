import streamlit as st
import pandas as pd
import numpy as np
import os
import re

# 頁面設定
st.set_page_config(
    page_title="Music Recommendation System",
    page_icon="🎵",
    layout="wide"
)

# 自定義CSS美化
st.markdown("""
<style>
    /* 主標題樣式 */
    .main-title {
        font-size: 2.5em;
        font-weight: 700;
        color: #1E3A8A;
        text-align: center;
        margin-bottom: 0.5em;
        padding-bottom: 10px;
        border-bottom: 2px solid #E5E7EB;
    }
    
    /* 副標題樣式 */
    .sub-title {
        font-size: 1.1em;
        color: #6B7280;
        text-align: center;
        margin-bottom: 2em;
        font-weight: 300;
    }
    
    /* 情境選擇器樣式 */
    .scenario-container {
        background-color: #F9FAFB;
        padding: 20px;
        border-radius: 10px;
        margin-bottom: 2em;
    }
    
    /* 歌曲列表樣式 */
    .song-item {
        padding: 12px 16px;
        margin: 6px 0;
        background: white;
        border-radius: 8px;
        border: 1px solid #E5E7EB;
        transition: all 0.2s ease;
        font-size: 1em;
    }
    
    .song-item:hover {
        border-color: #3B82F6;
        box-shadow: 0 2px 8px rgba(59, 130, 246, 0.1);
        transform: translateY(-1px);
    }
    
    .song-title {
        font-weight: 600;
        color: #111827;
    }
    
    .song-artist {
        color: #6B7280;
        font-size: 0.95em;
    }
    
    /* 按鈕樣式 */
    .stButton > button {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        border: none;
        padding: 12px 28px;
        border-radius: 8px;
        font-weight: 500;
        font-size: 1em;
        transition: all 0.2s ease;
        width: 100%;
    }
    
    .stButton > button:hover {
        background: linear-gradient(135deg, #5a67d8 0%, #6b46c1 100%);
        transform: translateY(-1px);
        box-shadow: 0 4px 12px rgba(102, 126, 234, 0.2);
    }
    
    /* 統計卡片樣式 */
    .stats-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        padding: 20px;
        border-radius: 10px;
        text-align: center;
        margin: 10px 0;
    }
    
    .stats-number {
        font-size: 2em;
        font-weight: 700;
        margin: 10px 0;
    }
    
    .stats-label {
        font-size: 0.9em;
        opacity: 0.9;
    }
</style>
""", unsafe_allow_html=True)

# 標題
st.markdown('<div class="main-title">Music Recommendation System</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-title">Select a scenario to get personalized song recommendations</div>', unsafe_allow_html=True)

# ===== 組員的演算法設定 =====
SCENARIO_TO_EMOTION = {
    "深夜放鬆": [0.05, 0.05, 0.40, 0.50],
    "運動健身": [0.70, 0.30, 0.00, 0.00],
    "旅行": [0.55, 0.10, 0.05, 0.30],
    "失戀難過": [0.02, 0.25, 0.70, 0.03],
    "專注讀書": [0.05, 0.10, 0.05, 0.80],
    "派對狂歡": [0.90, 0.07, 0.01, 0.01],
    "通勤": [0.30, 0.00, 0.00, 0.70],
}

SCENARIO_TRANSLATIONS = {
    "深夜放鬆": "Late Night Relax",
    "運動健身": "Workout & Exercise",
    "旅行": "Road Trip",
    "失戀難過": "Heartbreak",
    "專注讀書": "Study Focus",
    "派對狂歡": "Party & Celebration",
    "通勤": "Daily Commute"
}

# ===== 輔助函數 =====
def parse_percentage(value):
    """將百分比字串轉換為浮點數"""
    if pd.isna(value):
        return 0.0
    
    value_str = str(value).strip()
    value_str = value_str.replace('%', '').strip()
    
    try:
        return float(value_str) / 100.0
    except:
        try:
            return float(value_str)
        except:
            return 0.0

def get_scenario_vector(scenario):
    """取得情境對應的情感向量"""
    if scenario not in SCENARIO_TO_EMOTION:
        return np.array([[0.25, 0.25, 0.25, 0.25]])
    
    q = np.array(SCENARIO_TO_EMOTION[scenario], dtype=float).reshape(1, -1)
    s = q.sum()
    if s <= 0:
        return np.array([[0.25, 0.25, 0.25, 0.25]])
    return q / s

def calculate_similarity(emotion1, emotion2):
    """計算餘弦相似度"""
    dot_product = sum(a * b for a, b in zip(emotion1, emotion2))
    norm1 = np.sqrt(sum(a * a for a in emotion1))
    norm2 = np.sqrt(sum(b * b for b in emotion2))
    
    if norm1 == 0 or norm2 == 0:
        return 0
    
    return dot_product / (norm1 * norm2)

def get_text_emotion_vector(user_text):
    """從文字中提取情感向量 - 按照組員的邏輯"""
    text = str(user_text).lower()
    
    # 組員的情緒關鍵詞邏輯（從程式碼中提取）
    happy_words = ['happy', 'joy', 'love', 'smile', 'fun', 'party', 'dance', 'celebrate']
    angry_words = ['angry', 'hate', 'fight', 'rage', 'mad', 'furious']
    sad_words = ['sad', 'cry', 'tear', 'hurt', 'pain', 'alone', 'miss', 'goodbye']
    calm_words = ['calm', 'peace', 'quiet', 'rest', 'sleep', 'dream', 'relax']
    
    happy_score = sum(text.count(word) for word in happy_words)
    angry_score = sum(text.count(word) for word in angry_words)
    sad_score = sum(text.count(word) for word in sad_words)
    calm_score = sum(text.count(word) for word in calm_words)
    
    scores = [happy_score, angry_score, sad_score, calm_score]
    total = sum(scores) + 0.001
    
    vec = np.array([scores], dtype=float) / total
    return vec

def recommend_songs(df, scenario_key, user_text=None, top_n=15, max_per_artist=2):
    """根據情境或文字推薦歌曲 - 完全按照組員的邏輯"""
    if df is None or df.empty:
        return pd.DataFrame()
    
    # 取得查詢向量
    if user_text:
        query_vector = get_text_emotion_vector(user_text)
        scenario_vector = query_vector.flatten()
    else:
        query_vector = get_scenario_vector(scenario_key)
        scenario_vector = query_vector.flatten()
    
    similarities = []
    
    # 使用預先計算的Q_prob來計算相似度
    for idx, row in df.iterrows():
        q1_prob = parse_percentage(row.get('Q1_prob', 0))
        q2_prob = parse_percentage(row.get('Q2_prob', 0))
        q3_prob = parse_percentage(row.get('Q3_prob', 0))
        q4_prob = parse_percentage(row.get('Q4_prob', 0))
        
        song_emotion = [q1_prob, q2_prob, q3_prob, q4_prob]
        similarity = calculate_similarity(song_emotion, scenario_vector)
        similarities.append(similarity)
    
    df_temp = df.copy()
    df_temp['similarity'] = similarities
    
    # 按照組員的邏輯排序
    if 'popularity' in df_temp.columns:
        df_temp = df_temp.sort_values(['similarity', 'popularity'], ascending=[False, False])
    else:
        df_temp = df_temp.sort_values('similarity', ascending=False)
    
    # 限制每位藝人的歌曲數量（按照組員的邏輯）
    picked_indices = []
    artist_count = {}
    
    for idx, row in df_temp.iterrows():
        artist = str(row.get('artist', 'Unknown'))
        if artist_count.get(artist, 0) >= max_per_artist:
            continue
        
        picked_indices.append(idx)
        artist_count[artist] = artist_count.get(artist, 0) + 1
        
        if len(picked_indices) >= top_n:
            break
    
    result = df_temp.loc[picked_indices]
    
    # 只保留需要的欄位
    cols_to_keep = []
    for col in ['artist', 'song', 'similarity']:
        if col in result.columns:
            cols_to_keep.append(col)
    
    return result[cols_to_keep].reset_index(drop=True)

# ===== 主界面 =====
st.markdown('<div class="scenario-container">', unsafe_allow_html=True)

mode = st.radio(
    "Choose Input Method",
    ["Select Scenario", "Describe Your Mood"],
    horizontal=True,
    index=0
)

if mode == "Select Scenario":
    col1, col2 = st.columns([3, 1])
    
    with col1:
        scenarios = list(SCENARIO_TRANSLATIONS.keys())
        selected_scenario_cn = st.selectbox(
            "Select Listening Scenario",
            scenarios,
            index=0,
            format_func=lambda x: SCENARIO_TRANSLATIONS[x]  # 只顯示英文
        )
        selected_scenario = SCENARIO_TRANSLATIONS[selected_scenario_cn]
        selected_key = selected_scenario_cn
        
    with col2:
        st.write("")

else:
    col1, col2 = st.columns([3, 1])
    
    with col1:
        user_text = st.text_area(
            "Describe your mood or situation",
            placeholder="e.g., I want to go to exercise!",
            height=100
        )
        selected_key = "custom"
        
    with col2:
        st.write("")

st.markdown('</div>', unsafe_allow_html=True)

col1, col2, col3 = st.columns([1, 2, 1])
with col2:
    get_recommendations = st.button(
        "Get Song Recommendations",
        type="primary",
        use_container_width=True
    )

st.markdown("---")

# ===== 顯示推薦結果 =====
if get_recommendations:
    # 讀取CSV檔案
    data_file = "all_songs_emotion_probabilities.csv"
    
    if os.path.exists(data_file):
        try:
            # 讀取CSV檔案
            df = pd.read_csv(data_file)
            
            # 檢查必要的欄位
            required_columns = ['Q1_prob', 'Q2_prob', 'Q3_prob', 'Q4_prob']
            missing_columns = [col for col in required_columns if col not in df.columns]
            
            if missing_columns:
                st.error(f"檔案缺少必要的欄位: {missing_columns}")
                st.stop()
            
            # 進行推薦
            recommendations = recommend_songs(
                df, selected_key, user_text if mode == "Describe Your Mood" else None
            )
            
            # 顯示情境標題
            if mode == "Describe Your Mood":
                display_scenario = "Your Mood"
            else:
                display_scenario = selected_scenario
            
            st.markdown(f"### Recommended Songs for **{display_scenario}**")
            st.caption(f"Showing {len(recommendations)} personalized recommendations")
            
            # 根據模式顯示不同的統計卡片
            if mode == "Select Scenario":
                # 選擇情境模式：顯示三張卡片
                col1, col2, col3 = st.columns(3)
                
                with col1:
                    st.markdown(f"""
                    <div class="stats-card">
                        <div class="stats-number">{len(recommendations)}</div>
                        <div class="stats-label">Total Songs</div>
                    </div>
                    """, unsafe_allow_html=True)
                
                with col2:
                    unique_artists = recommendations["artist"].nunique() if "artist" in recommendations.columns else 0
                    st.markdown(f"""
                    <div class="stats-card">
                        <div class="stats-number">{unique_artists}</div>
                        <div class="stats-label">Unique Artists</div>
                    </div>
                    """, unsafe_allow_html=True)
                
                with col3:
                    scenario_word = selected_scenario.split()[0]
                    st.markdown(f"""
                    <div class="stats-card">
                        <div class="stats-number">{scenario_word}</div>
                        <div class="stats-label">Scenario</div>
                    </div>
                    """, unsafe_allow_html=True)
            else:
                # 文字輸入模式：只顯示兩張卡片
                col1, col2 = st.columns(2)
                
                with col1:
                    st.markdown(f"""
                    <div class="stats-card">
                        <div class="stats-number">{len(recommendations)}</div>
                        <div class="stats-label">Total Songs</div>
                    </div>
                    """, unsafe_allow_html=True)
                
                with col2:
                    unique_artists = recommendations["artist"].nunique() if "artist" in recommendations.columns else 0
                    st.markdown(f"""
                    <div class="stats-card">
                        <div class="stats-number">{unique_artists}</div>
                        <div class="stats-label">Unique Artists</div>
                    </div>
                    """, unsafe_allow_html=True)
            
            # 顯示推薦歌曲
            st.markdown("---")
            st.markdown("### Song List")
            
            songs_container = st.container()
            
            with songs_container:
                for idx, row in recommendations.iterrows():
                    song = str(row.get("song", "Unknown Song")) if pd.notnull(row.get("song")) else "Unknown Song"
                    artist = str(row.get("artist", "Unknown Artist")) if pd.notnull(row.get("artist")) else "Unknown Artist"
                    
                    st.markdown(f"""
                    <div class="song-item">
                        <span class="song-title">{song}</span>
                        <span style="color: #9CA3AF; margin: 0 8px">|</span>
                        <span class="song-artist">{artist}</span>
                    </div>
                    """, unsafe_allow_html=True)
            
        except Exception as e:
            st.error(f"Error loading data: {str(e)}")
    else:
        st.error("Data file not found. Please make sure 'all_songs_emotion_probabilities.csv' is in the same directory.")

# 側邊欄資訊
st.sidebar.markdown("## About")
st.sidebar.markdown("""
This system recommends songs based on emotional analysis of lyrics.

**Features:**
- Emotion-based matching
- Personalized recommendations
- Two input methods: Scenario selection or text description

**How to use:**
1. Choose input method: Select scenario or describe your mood
2. Choose from predefined scenarios or type your own description
3. Click "Get Song Recommendations"
4. View your personalized playlist

**Available scenarios:**
- Late Night Relax
- Workout & Exercise
- Road Trip
- Study Focus
- Heartbreak
- Party & Celebration
- Daily Commute
""")

st.sidebar.markdown("---")