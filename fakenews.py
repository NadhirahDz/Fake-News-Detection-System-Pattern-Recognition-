"""
MINI PROJECT: FAKE NEWS DETECTION
COMPLETE STREAMLIT APPLICATION
Run in VS Code: streamlit run fakenews.py
"""

import streamlit as st
import pandas as pd
import numpy as np
import re
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.metrics import confusion_matrix, classification_report
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import PorterStemmer
import warnings
warnings.filterwarnings('ignore')

# Download NLTK resources
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt', quiet=True) #punkt- tokenize text into words

try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('stopwords', quiet=True) #common eng words to remove (the,a,is)

# ============================================================================
# PAGE CONFIGURATION
# ============================================================================

st.set_page_config(
    page_title="Fake News Detection System",
    page_icon="📰",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
    <style>
    .main-header {
        font-size: 2.5em;
        font-weight: bold;
        color: #2c3e50;
        text-align: center;
        margin-bottom: 10px;
    }
    .prediction-fake {
        padding: 20px;
        border-radius: 10px;
        background-color: #f8d7da;
        border: 2px solid #f5c6cb;
        color: #721c24;
    }
    .prediction-real {
        padding: 20px;
        border-radius: 10px;
        background-color: #d4edda;
        border: 2px solid #28a745;
        color: #155724;
    }
    </style>
""", unsafe_allow_html=True)

# ============================================================================
# SIDEBAR NAVIGATION
# ============================================================================

st.sidebar.markdown("# 📊 Navigation")
page = st.sidebar.radio(
    "Select Page:",
    ["🏠 Home", "📂 Step 1: Data Upload", "🧹 Step 2: Preprocessing", 
     "📈 Step 3: Visualization", "🤖 Step 4: Model Training", 
     "🔮 Step 5: Real-Time Prediction"]
)

# ============================================================================
# INITIALIZE SESSION STATE
# ============================================================================

if 'df' not in st.session_state:
    st.session_state.df = None
if 'X_train' not in st.session_state:
    st.session_state.X_train = None
if 'X_test' not in st.session_state:
    st.session_state.X_test = None
if 'y_train' not in st.session_state:
    st.session_state.y_train = None
if 'y_test' not in st.session_state:
    st.session_state.y_test = None
if 'vectorizer' not in st.session_state:
    st.session_state.vectorizer = None
if 'model' not in st.session_state:
    st.session_state.model = None
if 'metrics' not in st.session_state:
    st.session_state.metrics = None

# ============================================================================
# PAGE 1: HOME
# ============================================================================

if page == "🏠 Home":
    st.markdown('<div class="main-header">📰 Fake News Detection System</div>', unsafe_allow_html=True)
    
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Project Type", "Mini Project")
    with col2:
        st.metric("Domain", "NLP & ML")
    with col3:
        st.metric("Subject", "Pattern Recognition")
    
    st.markdown("---")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("📌 What is Fake News?")
        st.write("""
        Fake news refers to deliberately false or misleading information presented as news. 
        It can:
        - Spread misinformation rapidly
        - Influence public opinion
        - Affect political outcomes
        - Cause real-world harm
        
        This system uses **Machine Learning** to detect fake news automatically.
        """)
    
    with col2:
        st.subheader("🚀 How This System Works")
        st.write("""
        **5 Simple Steps:**
        
        1. **Upload Dataset** - CSV with news articles
        2. **Preprocessing** - Clean and prepare text
        3. **Visualization** - Explore the data
        4. **Train Model** - Build AI model
        5. **Predict** - Test on new articles
        
        Use the sidebar to navigate through each step!
        """)
    
    st.info("ℹ️ This system uses NLP (Natural Language Processing) and Machine Learning to classify news as Real or Fake.")

# ============================================================================
# PAGE 2: DATA UPLOAD
# ============================================================================

elif page == "📂 Step 1: Data Upload":
    st.markdown("# Step 1: Upload Your Dataset")
    
    st.write("Upload a CSV file containing news articles with a 'text' or 'content' column and a 'label' column.")
    
    uploaded_file = st.file_uploader("Choose CSV file", type=["csv"])
    
    if uploaded_file is not None:
        st.session_state.df = pd.read_csv(uploaded_file)
        
        st.success("✓ Dataset uploaded successfully!")
        
        col1, col2, col3, col4 = st.columns(4) #show dataset statistics (rows,column) 
        with col1:
            st.metric("Total Articles", st.session_state.df.shape[0])
        with col2:
            st.metric("Total Columns", st.session_state.df.shape[1])
        with col3:
            st.metric("File Size", f"{uploaded_file.size / 1024:.2f} KB")
        with col4:
            st.metric("Missing Values", st.session_state.df.isnull().sum().sum())
        
        st.subheader("📋 Dataset Preview")
        st.dataframe(st.session_state.df.head(10)) #display 10 rows
        
        st.subheader("📊 Dataset Information")
        st.write(f"**Columns:** {st.session_state.df.columns.tolist()}")
        st.write(f"**Data Types:**")
        st.write(st.session_state.df.dtypes)
        
        st.success("✓ Ready for Step 2: Preprocessing")
    else:
        st.info("👈 Please upload a CSV file to begin")

# ============================================================================
# PAGE 3: PREPROCESSING
# ============================================================================

elif page == "🧹 Step 2: Preprocessing":
    st.markdown("# Step 2: Data Preprocessing")
    
    if st.session_state.df is None:
        st.warning("⚠️ Please upload dataset in Step 1 first!")
    else:
        st.write("Clean and prepare the text data for model training.")
        
        # Preprocessing options
        col1, col2, col3 = st.columns(3)
        with col1:
            remove_missing = st.checkbox("Remove missing values", value=True)
        with col2:
            lowercase = st.checkbox("Convert to lowercase", value=True)
        with col3:
            remove_punc = st.checkbox("Remove punctuation", value=True)
        
        if st.button("🔄 Apply Preprocessing"): #user click button
            df = st.session_state.df.copy()
            
            # Identify text and label columns
            text_col = None
            label_col = None
            
            for col in df.columns:
                if 'text' in col.lower() or 'content' in col.lower():
                    text_col = col
                if 'label' in col.lower():
                    label_col = col
            
            if label_col is None:
                label_col = df.columns[-1]
            
            if text_col is None:
                text_col = df.columns[0]
            
            st.info(f"Using '{text_col}' as text column and '{label_col}' as label column")
            
            # Remove missing values
            if remove_missing:
                df = df.dropna(subset=[text_col])
            
            # Text cleaning function
            def clean_text(text):
                if not isinstance(text, str):
                    return ""
                if lowercase:
                    text = text.lower() #convert to lowercase
                # Remove URLs
                text = re.sub(r'http\S+|www\S+|https\S+', '', text)
                # Remove emails
                text = re.sub(r'\S+@\S+', '', text)
                if remove_punc:
                    text = re.sub(r'[^a-zA-Z\s]', '', text) #remove special characters
                # Remove extra whitespace
                text = re.sub(r'\s+', ' ', text).strip() #remove extra spaces
                return text
            
            # Apply cleaning
            with st.spinner("Cleaning text..."):
                df['cleaned_text'] = df[text_col].apply(clean_text)
            
            # Tokenization and stopword removal
            def preprocess_text(text):
                if not isinstance(text, str) or len(text) == 0:
                    return ""
                try:
                    tokens = word_tokenize(text) #split text into words
                    stop_words = set(stopwords.words('english')) #buang (the,is,an,etc)
                    tokens = [word for word in tokens if word not in stop_words and len(word) > 2]
                    stemmer = PorterStemmer()
                    tokens = [stemmer.stem(word) for word in tokens]
                    #stemmer.stem(word) - reduce word to its root. Speading>spread 
                    return ' '.join(tokens)
                except:
                    return text
            
            with st.spinner("Tokenizing and removing stopwords..."):
                df['processed_text'] = df['cleaned_text'].apply(preprocess_text)
            
            df['label'] = df[label_col]
            st.session_state.df = df
            
            st.success("✓ Preprocessing complete!")
            
            st.subheader("📝 Text Preprocessing Example")
            col1, col2, col3 = st.columns(3)
            
            with col1:
                st.write("**Original Text:**")
                st.write(df[text_col].iloc[0][:150] + "...")
            
            with col2: #create cleaned_text column (no URLs,punctuation)
                st.write("**Cleaned Text:**") 
                st.write(df['cleaned_text'].iloc[0][:150] + "...")
            
            with col3: #create processed_text column (tokens, no stopwords,stemmed)
                st.write("**Processed Text:**")
                st.write(df['processed_text'].iloc[0][:150] + "...")
            
            st.success("✓ Ready for Step 3: Visualization")

# ============================================================================
# PAGE 4: VISUALIZATION
# ============================================================================

elif page == "📈 Step 3: Visualization":
    st.markdown("# Step 3: Data Visualization")
    
    if st.session_state.df is None or 'processed_text' not in st.session_state.df.columns:
        st.warning("⚠️ Please complete Step 2: Preprocessing first!")
    else:
        df = st.session_state.df
        st.write("Explore the dataset with visualizations.")
        
        # Create label mapping
        label_names = {0: 'Fake News', 1: 'Real News'}
        
        col1, col2 = st.columns(2)
        
        # Label distribution
        with col1:
            st.subheader("📊 Label Distribution")
            fig, ax = plt.subplots(figsize=(8, 5))
            label_counts = df['label'].value_counts().sort_index()
            
            # Map labels to names and colors
            names = [label_names.get(idx, f'Label {idx}') for idx in label_counts.index]
            colors = ['#e74c3c' if idx == 0 else '#27ae60' for idx in label_counts.index]
            
            ax.bar(range(len(label_counts)), label_counts.values, color=colors)
            ax.set_xticks(range(len(label_counts)))
            ax.set_xticklabels(names, fontweight='bold')
            ax.set_ylabel('Count')
            ax.set_title('Article Distribution by Label')
            
            for i, v in enumerate(label_counts.values):
                ax.text(i, v + 50, str(v), ha='center', fontweight='bold')
            st.pyplot(fig)
        
        # Label percentage
        with col2:
            st.subheader("📈 Label Percentage")
            fig, ax = plt.subplots(figsize=(8, 5))
            label_pct = df['label'].value_counts(normalize=True).sort_index() * 100
            
            # Map labels to names and colors
            names = [label_names.get(idx, f'Label {idx}') for idx in label_pct.index]
            colors = ['#e74c3c' if idx == 0 else '#27ae60' for idx in label_pct.index]
            
            ax.pie(label_pct.values, labels=names, autopct='%1.1f%%', 
                   colors=colors, textprops={'fontweight': 'bold'})
            ax.set_title('Percentage Distribution')
            st.pyplot(fig)
        
        # Text statistics
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("📝 Text Length Distribution")
            df['text_length'] = df['processed_text'].apply(len)
            fig, ax = plt.subplots(figsize=(8, 5))
            ax.hist(df['text_length'], bins=30, color='#3498db', edgecolor='black')
            ax.set_xlabel('Text Length (characters)')
            ax.set_ylabel('Frequency')
            ax.set_title('Distribution of Text Lengths')
            st.pyplot(fig)
        
        with col2:
            st.subheader("📊 Word Count Distribution")
            df['word_count'] = df['processed_text'].apply(lambda x: len(x.split()))
            fig, ax = plt.subplots(figsize=(8, 5))
            ax.hist(df['word_count'], bins=30, color='#2ecc71', edgecolor='black')
            ax.set_xlabel('Word Count')
            ax.set_ylabel('Frequency')
            ax.set_title('Distribution of Word Counts')
            st.pyplot(fig)
        
        st.success("✓ Ready for Step 4: Model Training")

# ============================================================================
# PAGE 5: MODEL TRAINING
# ============================================================================

elif page == "🤖 Step 4: Model Training":
    st.markdown("# Step 4: Train Prediction Model")
    
    if st.session_state.df is None or 'processed_text' not in st.session_state.df.columns:
        st.warning("⚠️ Please complete Step 2: Preprocessing first!")
    else:
        st.write("Train machine learning models to detect fake news.")
        
        # Model selection
        model_choice = st.selectbox(
            "Choose a model to train:",
            ["Logistic Regression", "Naive Bayes"]
        )
        
        if st.button("🚀 Train Model"):
            df = st.session_state.df
            
            with st.spinner("Training model... Please wait"):
                # Train-test split
                X_train, X_test, y_train, y_test = train_test_split(
                    df['processed_text'], 
                    df['label'],
                    test_size=0.2,
                    random_state=42,
                    stratify=df['label']
                    #X_train = 80% of data, X_test = 20% of data 
                    #y_train = 80% of labels, y_test = 20% of labels
                )
                
                # TF-IDF vectorization
                vectorizer = TfidfVectorizer(max_features=5000, min_df=5, max_df=0.7, stop_words='english')
                X_train_tfidf = vectorizer.fit_transform(X_train)
                X_test_tfidf = vectorizer.transform(X_test)
                
                # Train model
                if model_choice == "Logistic Regression":
                    model = LogisticRegression(max_iter=1000, random_state=42, n_jobs=-1)
                else:
                    model = MultinomialNB()
                
                model.fit(X_train_tfidf, y_train)
                
                # Make predictions
                y_pred = model.predict(X_test_tfidf)
                
                # Calculate metrics
                accuracy = accuracy_score(y_test, y_pred)
                precision = precision_score(y_test, y_pred, average='weighted', zero_division=0) #% of predicted fakes that are actually fake
                recall = recall_score(y_test, y_pred, average='weighted', zero_division=0) #% of actual fakes that model catches
                f1 = f1_score(y_test, y_pred, average='weighted', zero_division=0) # Balance between precision and recall
                
                # Save to session
                st.session_state.model = model
                st.session_state.vectorizer = vectorizer
                st.session_state.X_train = X_train
                st.session_state.X_test = X_test
                st.session_state.y_train = y_train
                st.session_state.y_test = y_test
                st.session_state.metrics = {
                    'accuracy': accuracy,
                    'precision': precision,
                    'recall': recall,
                    'f1_score': f1
                }
            
            st.success("✓ Model trained successfully!")
            
            # Display metrics
            st.subheader("📊 Model Performance Metrics")
            col1, col2, col3, col4 = st.columns(4)
            
            with col1:
                st.metric("Accuracy", f"{st.session_state.metrics['accuracy']:.4f}", f"{st.session_state.metrics['accuracy']*100:.2f}%")
            with col2:
                st.metric("Precision", f"{st.session_state.metrics['precision']:.4f}")
            with col3:
                st.metric("Recall", f"{st.session_state.metrics['recall']:.4f}")
            with col4:
                st.metric("F1-Score", f"{st.session_state.metrics['f1_score']:.4f}")
            
            # Metrics visualization
            st.subheader("📈 Metrics Visualization")
            metrics_df = pd.DataFrame({
                "Metric": ["Accuracy", "Precision", "Recall", "F1-Score"],
                "Score": [st.session_state.metrics['accuracy'], st.session_state.metrics['precision'], 
                         st.session_state.metrics['recall'], st.session_state.metrics['f1_score']]
            })
            
            fig, ax = plt.subplots(figsize=(10, 6))
            ax.bar(metrics_df["Metric"], metrics_df["Score"], color=['#3498db', '#2ecc71', '#f39c12', '#e74c3c'])
            ax.set_ylim([0, 1])
            ax.set_ylabel("Score")
            ax.set_title("Model Performance Metrics")
            for i, v in enumerate(metrics_df["Score"]):
                ax.text(i, v + 0.02, f'{v:.4f}', ha='center', fontweight='bold')
            st.pyplot(fig)
            
            st.success("✓ Ready for Step 5: Real-Time Prediction")

# ============================================================================
# PAGE 6: REAL-TIME PREDICTION
# ============================================================================

elif page == "🔮 Step 5: Real-Time Prediction":
    st.markdown("# Step 5: Real-Time Fake News Prediction")
    
    if st.session_state.model is None:
        st.warning("⚠️ Please train the model in Step 4 first!")
    else:
        st.write("Test the trained model with new news articles (Live-Stream Simulation)")
        
        st.subheader("📰 Enter News Article")
        
        col1, col2 = st.columns(2)
        
        with col1:
            article_content = st.text_area("Article Content:", height=200)
        
        with col2:
            st.subheader("📊 Model Info")
            st.write(f"**Accuracy:** {st.session_state.metrics['accuracy']*100:.2f}%")
            st.write(f"**Precision:** {st.session_state.metrics['precision']:.4f}")
            st.write(f"**Recall:** {st.session_state.metrics['recall']:.4f}")
            st.write(f"**F1-Score:** {st.session_state.metrics['f1_score']:.4f}")
        
        if st.button("🔍 Predict"):
            if not article_content.strip():
                st.warning("⚠️ Please enter article content!")
            else:
                # Combine title and content
                #full_text = article_title + " " + article_content
                
                # Preprocess
                def clean_text(text):
                    if not isinstance(text, str):
                        return ""
                    text = text.lower()
                    text = re.sub(r'http\S+|www\S+|https\S+', '', text)
                    text = re.sub(r'\S+@\S+', '', text)
                    text = re.sub(r'[^a-zA-Z\s]', '', text)
                    text = re.sub(r'\s+', ' ', text).strip()
                    return text
                
                def preprocess_text(text):
                    if not isinstance(text, str) or len(text) == 0:
                        return ""
                    try:
                        tokens = word_tokenize(text)
                        stop_words = set(stopwords.words('english'))
                        tokens = [word for word in tokens if word not in stop_words and len(word) > 2]
                        stemmer = PorterStemmer()
                        tokens = [stemmer.stem(word) for word in tokens]
                        return ' '.join(tokens)
                    except:
                        return text
                
                cleaned = clean_text(article_content)
                processed = preprocess_text(cleaned)
                
                # Vectorize and predict
                vectorized = st.session_state.vectorizer.transform([processed])
                prediction = st.session_state.model.predict(vectorized)[0]
                
                try:
                    probability = st.session_state.model.predict_proba(vectorized)[0]
                    confidence = max(probability) * 100
                except:
                    confidence = 85.0
                
                # Display result
                st.subheader("🎯 Prediction Result")
                
                if prediction == 0: #0-fake news
                    st.markdown(f"""
                    <div class="prediction-fake">
                    <h2>❌ FAKE NEWS DETECTED</h2>
                    <p><strong>Confidence:</strong> {confidence:.2f}%</p>
                    <p>This article appears to be misinformation or fake news.</p>
                    </div>
                    """, unsafe_allow_html=True)
                else:
                    st.markdown(f"""
                    <div class="prediction-real">
                    <h2>✅ REAL NEWS</h2>
                    <p><strong>Confidence:</strong> {confidence:.2f}%</p>
                    <p>This article appears to be authentic and credible.</p>
                    </div>
                    """, unsafe_allow_html=True)