from flask import Flask, render_template, request
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.cluster import KMeans
from sklearn.metrics import mean_squared_error, accuracy_score, confusion_matrix
import base64
from io import BytesIO

app = Flask(__name__)

# Configure matplotlib for better-looking plots
plt.style.use('dark_background')
sns.set_palette("husl")

def plot_to_base64(fig):
    """Convert matplotlib figure to base64 string"""
    buf = BytesIO()
    fig.savefig(buf, format='png', bbox_inches='tight', facecolor='#0f172a', dpi=100)
    buf.seek(0)
    img_base64 = base64.b64encode(buf.read()).decode('utf-8')
    plt.close(fig)
    return f"data:image/png;base64,{img_base64}"

@app.route("/", methods=["GET", "POST"])
def home():
    if request.method == "POST":
        
        # ================= LOAD DATA =================
        df = pd.read_csv("StudentsPerformance.csv")
        
        # ================= PREPROCESSING =================
        # Create average score
        df["avg_score"] = (
            df["math score"] + 
            df["reading score"] + 
            df["writing score"]
        ) / 3
        
        # Encode categorical columns
        le = LabelEncoder()
        df_encoded = df.copy()
        for col in df_encoded.select_dtypes(include='object'):
            df_encoded[col] = le.fit_transform(df_encoded[col])
        
        # Features and target
        X = df_encoded.drop("avg_score", axis=1)
        y = df_encoded["avg_score"]
        
        # Scale features
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
        
        # ================= REGRESSION =================
        X_train, X_test, y_train, y_test = train_test_split(
            X_scaled, y, test_size=0.2, random_state=42
        )
        
        reg_model = LinearRegression()
        reg_model.fit(X_train, y_train)
        y_pred = reg_model.predict(X_test)
        
        mse = mean_squared_error(y_test, y_pred)
        rmse = np.sqrt(mse)
        
        # ================= CLASSIFICATION =================
        # Create binary classification (pass/fail at 50)
        y_class = (y > 50).astype(int)
        
        X_train_c, X_test_c, y_train_c, y_test_c = train_test_split(
            X_scaled, y_class, test_size=0.2, random_state=42
        )
        
        clf = LogisticRegression(max_iter=1000)
        clf.fit(X_train_c, y_train_c)
        y_pred_class = clf.predict(X_test_c)
        
        acc = accuracy_score(y_test_c, y_pred_class) * 100
        
        # ================= CLUSTERING =================
        kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
        clusters = kmeans.fit_predict(X_scaled)
        
        # ================= VISUALIZATIONS =================
        
        # 1. CORRELATION HEATMAP
        fig1, ax1 = plt.subplots(figsize=(10, 8))
        corr = df_encoded.corr()
        sns.heatmap(corr, annot=True, fmt='.2f', cmap='coolwarm', 
                    square=True, ax=ax1, cbar_kws={'shrink': 0.8})
        ax1.set_title('Feature Correlation Heatmap', fontsize=16, pad=20, weight='bold')
        heatmap_img = plot_to_base64(fig1)
        
        # 2. ACTUAL VS PREDICTED (REGRESSION)
        fig2, ax2 = plt.subplots(figsize=(10, 6))
        ax2.scatter(y_test, y_pred, alpha=0.6, s=50, c='#60a5fa', 
                   edgecolors='white', linewidth=0.5)
        ax2.plot([y_test.min(), y_test.max()], 
                [y_test.min(), y_test.max()], 
                'r--', lw=2, label='Perfect Prediction')
        ax2.set_xlabel('Actual Score', fontsize=12, weight='bold')
        ax2.set_ylabel('Predicted Score', fontsize=12, weight='bold')
        ax2.set_title('Regression: Actual vs Predicted Scores', fontsize=14, weight='bold', pad=15)
        ax2.legend(fontsize=11)
        ax2.grid(True, alpha=0.2)
        regression_img = plot_to_base64(fig2)
        
        # 3. RESIDUAL PLOT
        residuals = y_test - y_pred
        fig3, ax3 = plt.subplots(figsize=(10, 6))
        ax3.scatter(y_pred, residuals, alpha=0.6, s=50, c='#a78bfa', 
                   edgecolors='white', linewidth=0.5)
        ax3.axhline(y=0, color='#ef4444', linestyle='--', linewidth=2)
        ax3.set_xlabel('Predicted Score', fontsize=12, weight='bold')
        ax3.set_ylabel('Residuals', fontsize=12, weight='bold')
        ax3.set_title('Residual Plot', fontsize=14, weight='bold', pad=15)
        ax3.grid(True, alpha=0.2)
        residual_img = plot_to_base64(fig3)
        
        # 4. CONFUSION MATRIX
        cm = confusion_matrix(y_test_c, y_pred_class)
        fig4, ax4 = plt.subplots(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                   square=True, ax=ax4, cbar_kws={'shrink': 0.8},
                   xticklabels=['Failed', 'Passed'],
                   yticklabels=['Failed', 'Passed'])
        ax4.set_xlabel('Predicted', fontsize=12, weight='bold')
        ax4.set_ylabel('Actual', fontsize=12, weight='bold')
        ax4.set_title('Confusion Matrix', fontsize=14, weight='bold', pad=15)
        confusion_img = plot_to_base64(fig4)
        
        # 5. KMEANS CLUSTERING
        fig5, ax5 = plt.subplots(figsize=(10, 6))
        scatter = ax5.scatter(df['math score'], df['reading score'], 
                             c=clusters, cmap='viridis', s=60, alpha=0.7, 
                             edgecolors='white', linewidth=0.5)
        ax5.set_xlabel('Math Score', fontsize=12, weight='bold')
        ax5.set_ylabel('Reading Score', fontsize=12, weight='bold')
        ax5.set_title('K-Means Clustering (3 Clusters)', fontsize=14, weight='bold', pad=15)
        ax5.grid(True, alpha=0.2)
        plt.colorbar(scatter, ax=ax5, label='Cluster')
        cluster_img = plot_to_base64(fig5)
        
        # 6. SCORE DISTRIBUTION BY GENDER
        fig6, ax6 = plt.subplots(figsize=(10, 6))
        df.boxplot(column=['math score', 'reading score', 'writing score'], 
                   by='gender', ax=ax6, patch_artist=True)
        ax6.set_title('Score Distribution by Gender', fontsize=14, weight='bold', pad=15)
        ax6.set_xlabel('Gender & Subject', fontsize=12, weight='bold')
        ax6.set_ylabel('Score', fontsize=12, weight='bold')
        plt.suptitle('')  # Remove default title
        gender_dist_img = plot_to_base64(fig6)
        
        # 7. TEST PREPARATION IMPACT
        fig7, ax7 = plt.subplots(figsize=(10, 6))
        prep_impact = df.groupby('test preparation course')[['math score', 'reading score', 'writing score']].mean()
        prep_impact.plot(kind='bar', ax=ax7, color=['#60a5fa', '#a78bfa', '#f472b6'])
        ax7.set_title('Impact of Test Preparation on Scores', fontsize=14, weight='bold', pad=15)
        ax7.set_xlabel('Test Preparation', fontsize=12, weight='bold')
        ax7.set_ylabel('Average Score', fontsize=12, weight='bold')
        ax7.legend(['Math', 'Reading', 'Writing'], fontsize=11)
        ax7.grid(True, alpha=0.2, axis='y')
        plt.xticks(rotation=0)
        prep_img = plot_to_base64(fig7)
        
        # 8. PARENTAL EDUCATION IMPACT
        fig8, ax8 = plt.subplots(figsize=(12, 6))
        parent_impact = df.groupby('parental level of education')['avg_score'].mean().sort_values()
        parent_impact.plot(kind='barh', ax=ax8, color='#8b5cf6')
        ax8.set_title('Average Score by Parental Education Level', fontsize=14, weight='bold', pad=15)
        ax8.set_xlabel('Average Score', fontsize=12, weight='bold')
        ax8.set_ylabel('Parental Education', fontsize=12, weight='bold')
        ax8.grid(True, alpha=0.2, axis='x')
        parent_edu_img = plot_to_base64(fig8)
        
        # ================= STATISTICS =================
        total_students = len(df)
        passed = int((df['avg_score'] > 50).sum())
        failed = total_students - passed
        avg_math = round(df['math score'].mean(), 1)
        avg_reading = round(df['reading score'].mean(), 1)
        avg_writing = round(df['writing score'].mean(), 1)
        
        # ================= PREPARE DATA FOR TEMPLATE =================
        data = {
            'size': total_students,
            'passed': passed,
            'failed': failed,
            'acc': round(acc, 2),
            'mse': round(mse, 2),
            'rmse': round(rmse, 2),
            'avg_math': avg_math,
            'avg_reading': avg_reading,
            'avg_writing': avg_writing,
            
            'heatmap': heatmap_img,
            'regression': regression_img,
            'residual': residual_img,
            'confusion': confusion_img,
            'cluster': cluster_img,
            'gender_dist': gender_dist_img,
            'prep_impact': prep_img,
            'parent_edu': parent_edu_img
        }
        
        return render_template("index.html", data=data)
    
    return render_template("index.html", data=None)

if __name__ == "__main__":
    app.run(debug=True)