import streamlit as st
import pandas as pd
import numpy as np
import pickle
import matplotlib.pyplot as plt
import seaborn as sns
import os

# Set page configuration
st.set_page_config(
    page_title="E-Commerce Analytics & Recommendation Dashboard",
    page_icon="🛍️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --------------------------------------------------------------------
# 📂 DATA & MODEL LOADING FUNCTIONS
# --------------------------------------------------------------------
@st.cache_data
def load_raw_data():
    if os.path.exists('online_retail.csv'):
        df = pd.read_csv('online_retail.csv')
        df = df.dropna(subset=['CustomerID'])
        df = df[~df['InvoiceNo'].astype(str).str.startswith('C')]
        df = df[(df['Quantity'] > 0) & (df['UnitPrice'] > 0)]
        df['InvoiceDate'] = pd.to_datetime(df['InvoiceDate'])
        df['TotalAmount'] = df['Quantity'] * df['UnitPrice']
        # Clean product descriptions for consistency
        df['Description'] = df['Description'].str.strip()
        return df
    return None

@st.cache_data
def load_customer_data():
    if os.path.exists('online_retail_customer_clusters.csv'):
        return pd.read_csv('online_retail_customer_clusters.csv')
    return None

@st.cache_resource
def load_clustering_model():
    if os.path.exists('rfm_kmeans_model.pkl'):
        with open('rfm_kmeans_model.pkl', 'rb') as f:
            return pickle.load(f)
    return None

# Load resources
df_raw = load_raw_data()
rfm_df = load_customer_data()
model_data = load_clustering_model()

# --------------------------------------------------------------------
# 🧭 SIDEBAR NAVIGATION
# --------------------------------------------------------------------
st.sidebar.title("🛍️ Retail Analytics")
st.sidebar.markdown("---")
page = st.sidebar.radio(
    "Navigate Sections",
    [
        "Overview & KPI Cards", 
        "Exploratory Data Analysis", 
        "Customer Segmentation (RFM)", 
        "Customer Segments Engine",  # Updated Page
        "Product Recommendations"     # New Page
    ]
)

st.sidebar.markdown("---")
st.sidebar.info(
    "This dashboard helps identify high-value buyers, manage customer segments, "
    "and serve intelligent product recommendations using collaborative affinity structures."
)

# Verify dependencies exist
if rfm_df is None or model_data is None or df_raw is None:
    st.error("⚠️ Missing required data files. Please ensure `online_retail.csv`, `online_retail_customer_clusters.csv`, and `rfm_kmeans_model.pkl` are present in this folder.")
    st.stop()

scaler = model_data['scaler']
kmeans_model = model_data['kmeans']
cluster_map = model_data['cluster_map']

# --------------------------------------------------------------------
# 📈 PAGE 1: OVERVIEW & KEY METRICS
# --------------------------------------------------------------------
if page == "Overview & KPI Cards":
    st.title("📊 Customer Behavior & Revenue Overview")
    st.markdown("A macro perspective on total customer distribution and standard RFM metrics.")
    
    total_customers = rfm_df['CustomerID'].nunique()
    avg_recency = rfm_df['Recency'].mean()
    avg_freq = rfm_df['Frequency'].mean()
    total_rev = rfm_df['Monetary'].sum()

    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric(label="Total Tracked Customers", value=f"{total_customers:,}")
    with col2:
        st.metric(label="Average Recency", value=f"{avg_recency:.1f} Days")
    with col3:
        st.metric(label="Avg Frequency", value=f"{avg_freq:.1f} purchases")
    with col4:
        st.metric(label="Total Segmented Revenue", value=f"${total_rev:,.2f}")

    st.markdown("---")
    st.subheader("📋 Segment Breakdown Sample View")
    
    selected_segment = st.multiselect("Filter by Segment:", options=rfm_df['Segment'].unique(), default=rfm_df['Segment'].unique())
    filtered_df = rfm_df[rfm_df['Segment'].isin(selected_segment)]
    st.dataframe(filtered_df.head(100), use_container_width=True)

# --------------------------------------------------------------------
# 🔍 PAGE 2: EXPLORATORY DATA ANALYSIS (EDA)
# --------------------------------------------------------------------
elif page == "Exploratory Data Analysis":
    st.title("📌 Exploratory Data Analysis Plots")
    tab1, tab2, tab3 = st.tabs(["Global Volumes & Trends", "Value Distributions", "Recommendation Correlation Matrix"])
    
    with tab1:
        col1, col2 = st.columns(2)
        with col1:
            st.subheader("Country Distribution Matrix")
            country_counts = df_raw['Country'].value_counts().reset_index()
            country_counts.columns = ['Country', 'Count']
            
            fig, ax = plt.subplots(figsize=(10, 6))
            sns.barplot(data=country_counts.head(10), x='Count', y='Country', ax=ax, palette='viridis')
            ax.set_title('Top 10 Countries by Transaction Volume')
            plt.tight_layout()
            st.pyplot(fig)
            
        with col2:
            st.subheader("Top Performing SKUs")
            top_products = df_raw.groupby('Description')['Quantity'].sum().reset_index()
            top_products = top_products.sort_values(by='Quantity', ascending=False).head(10)
            
            fig, ax = plt.subplots(figsize=(10, 6))
            sns.barplot(data=top_products, x='Quantity', y='Description', ax=ax, palette='magma')
            ax.set_title('Top 10 Selling Products by Quantity')
            plt.tight_layout()
            st.pyplot(fig)
                
        st.markdown("---")
        st.subheader("Periodic Timeline Trends")
        df_raw['YearMonth'] = df_raw['InvoiceDate'].dt.to_period('M')
        monthly_sales = df_raw.groupby('YearMonth')['TotalAmount'].sum().reset_index()
        monthly_sales['YearMonth'] = monthly_sales['YearMonth'].astype(str)
        
        fig, ax = plt.subplots(figsize=(12, 5))
        sns.lineplot(data=monthly_sales, x='YearMonth', y='TotalAmount', marker='o', ax=ax, color='b', linewidth=2)
        ax.set_title('Monthly Purchase Trends (Total Revenue)')
        ax.set_xticklabels(monthly_sales['YearMonth'], rotation=45)
        plt.tight_layout()
        st.pyplot(fig)

    with tab2:
        st.subheader("Statistical Density Spreads (RFM Parameters)")
        fig, axes = plt.subplots(1, 3, figsize=(18, 5))
        sns.histplot(rfm_df['Recency'], bins=30, ax=axes[0], kde=True, color='salmon')
        axes[0].set_title('Recency Distribution')

        sns.histplot(rfm_df['Frequency'], bins=30, ax=axes[1], kde=True, color='skyblue')
        axes[1].set_title('Frequency Distribution (Log Scale)')
        axes[1].set_xscale('log')

        sns.histplot(rfm_df['Monetary'], bins=30, ax=axes[2], kde=True, color='olive')
        axes[2].set_title('Monetary Distribution (Log Scale)')
        axes[2].set_xscale('log')
        plt.tight_layout()
        st.pyplot(fig)

    with tab3:
        st.subheader("Co-Occurrence Product Affinity Map")
        top15_desc = df_raw['Description'].value_counts().head(15).index.tolist()
        df_top15 = df_raw[df_raw['Description'].isin(top15_desc)]
        pivot = pd.crosstab(df_top15['InvoiceNo'], df_top15['Description'])
        corr_matrix = pivot.corr()
        
        fig, ax = plt.subplots(figsize=(12, 9))
        sns.heatmap(corr_matrix, annot=True, fmt=".2f", cmap='coolwarm', ax=ax, cbar=True, annot_kws={"size": 8})
        ax.set_title('Product Co-occurrence Heatmap (Top 15 Products)')
        plt.tight_layout()
        st.pyplot(fig)

# --------------------------------------------------------------------
# 🎯 PAGE 3: SEGMENTATION & CLUSTER ANALYSIS
# --------------------------------------------------------------------
elif page == "Customer Segmentation (RFM)":
    st.title("🎯 Machine Learning Customer Profiling")
    st.markdown("Validations and profiling outcomes generated via Log-Scaled StandardScaler + Sklearn KMeans clustering.")

    col1, col2 = st.columns([2, 3])
    with col1:
        st.subheader("Mathematical Convergence Evaluation")
        k_range = range(2, 8)
        precomputed_inertia = [6499.7, 4891.4, 3987.3, 3370.7, 2896.5, 2600.8]
        precomputed_silhouette = [0.434, 0.339, 0.335, 0.314, 0.313, 0.307]
        
        fig, ax1 = plt.subplots(figsize=(7, 5))
        ax1.set_xlabel('Number of Clusters (k)')
        ax1.set_ylabel('Inertia (SSE)', color='tab:red')
        ax1.plot(k_range, precomputed_inertia, marker='o', color='tab:red')
        ax1.tick_params(axis='y', labelcolor='tab:red')
        
        ax2 = ax1.twinx()  
        ax2.set_ylabel('Silhouette Score', color='tab:blue')
        ax2.plot(k_range, precomputed_silhouette, marker='x', color='tab:blue', linestyle='--')
        ax2.tick_params(axis='y', labelcolor='tab:blue')
        plt.title('Elbow Curve Validation Parameters')
        plt.tight_layout()
        st.pyplot(fig)

    with col2:
        st.subheader("Profile Averages Across Segments")
        profile_melted = rfm_df.groupby('Segment').agg({
            'Recency': 'mean', 'Frequency': 'mean', 'Monetary': 'mean'
        }).reset_index()

        fig, axes = plt.subplots(1, 3, figsize=(14, 5))
        order = ['High-Value', 'Regular', 'Occasional', 'At-Risk']
        sns.barplot(data=profile_melted, x='Segment', y='Recency', order=order, ax=axes[0], palette='Set2')
        axes[0].set_title('Avg Recency (Days)')
        axes[0].tick_params(axis='x', rotation=45)
        
        sns.barplot(data=profile_melted, x='Segment', y='Frequency', order=order, ax=axes[1], palette='Set2')
        axes[1].set_title('Avg Frequency (Orders)')
        axes[1].tick_params(axis='x', rotation=45)
        
        sns.barplot(data=profile_melted, x='Segment', y='Monetary', order=order, ax=axes[2], palette='Set2')
        axes[2].set_title('Avg Monetary (Spend)')
        axes[2].tick_params(axis='x', rotation=45)
        plt.tight_layout()
        st.pyplot(fig)

    st.markdown("---")
    st.subheader("Interactive Cluster Cluster Visualization Space")
    plot_type = st.radio("Choose Presentation Dimension", ["3D Geometry Scatter Plot", "2D Value Projections"])
    colors = {'High-Value': 'red', 'Regular': 'blue', 'Occasional': 'green', 'At-Risk': 'gray'}
    order = ['High-Value', 'Regular', 'Occasional', 'At-Risk']

    if plot_type == "3D Geometry Scatter Plot":
        fig = plt.figure(figsize=(10, 7))
        ax = fig.add_subplot(111, projection='3d')
        for segment, color in colors.items():
            subset = rfm_df[rfm_df['Segment'] == segment]
            ax.scatter(subset['Recency'], np.log1p(subset['Frequency']), np.log1p(subset['Monetary']), 
                       c=color, label=segment, alpha=0.6, edgecolors='w', s=40)
        ax.set_xlabel('Recency (Days)')
        ax.set_ylabel('Log(Frequency)')
        ax.set_zlabel('Log(Monetary)')
        ax.set_title('Dynamic 3D Visualization of Customer Clusters')
        ax.legend()
        plt.tight_layout()
        st.pyplot(fig)
    else:
        fig, ax = plt.subplots(figsize=(10, 6))
        sns.scatterplot(data=rfm_df, x='Recency', y=np.log1p(rfm_df['Monetary']), hue='Segment', hue_order=order, palette=colors, ax=ax, alpha=0.7)
        ax.set_title('Dynamic 2D Cluster Visualization (Recency vs Log(Monetary))')
        ax.set_xlabel('Recency (Days)')
        ax.set_ylabel('Log(Monetary Value)')
        plt.tight_layout()
        st.pyplot(fig)

# --------------------------------------------------------------------
# 🎯 PAGE 4: CUSTOMER SEGMENTATION ENGINE (MODULE 2)
# --------------------------------------------------------------------
elif page == "Customer Segments Engine":
    st.title("💡 Live Customer Segment Predictor")
    st.markdown("Input an individual customer's core RFM behavioral parameters to predict their mapped segmentation profile cluster instantly.")
    
    col1, col2 = st.columns(2)
    with col1:
        st.subheader("🔍 Input Customer Metrics")
        
        # Numeric Inputs as requested
        input_recency = st.number_input("Recency (in days)", min_value=0, max_value=365, value=30, step=1)
        input_frequency = st.number_input("Frequency (number of purchases)", min_value=1, max_value=500, value=5, step=1)
        input_monetary = st.number_input("Monetary (total spend)", min_value=1.0, max_value=500000.0, value=450.0, step=10.0)
        
        # Trigger Predict Button
        trigger_btn = st.button("Predict Cluster")

    with col2:
        st.subheader("Target Marketing Profile")
        
        if trigger_btn:
            # Transform and evaluate values through loaded ML pipeline units
            raw_input = np.array([[input_recency, input_frequency, input_monetary]])
            log_input = np.log1p(raw_input)
            scaled_input = scaler.transform(log_input)
            
            predicted_cluster = kmeans_model.predict(scaled_input)[0]
            predicted_label = cluster_map[predicted_cluster]
            
            # Show output Segment Cluster Label
            st.metric(label="Assigned Cluster Profile:", value=predicted_label)
            st.markdown("---")
            
            # Match semantic context strategy notes
            if predicted_label == "High-Value":
                st.success("🏆 **Strategic Action**: Enroll in VIP Loyalty Schemes, offer white-glove service, and provide early access to premium inventory.")
            elif predicted_label == "Regular":
                st.info("📈 **Strategic Action**: Deploy standard retention messaging, bundle offers, and set target point milestones.")
            elif predicted_label == "Occasional":
                st.warning("⚡ **Strategic Action**: Deliver flash deals, conditional shipping drops, or limited coupons to convert their next purchase.")
            elif predicted_label == "At-Risk":
                st.error("🚨 **Strategic Action**: Execute churn prevention tactics, offer steep win-back price discounts, or send customer satisfaction surveys.")

# --------------------------------------------------------------------
# 🎯 PAGE 5: PRODUCT RECOMMENDATION MODULE (MODULE 1)
# --------------------------------------------------------------------
elif page == "Product Recommendations":
    st.title("🤝 Collaborative Product Affinity Recommendations")
    st.markdown("Input an item name to extract alternate product recommendations using transactional co-occurrence correlations.")
    
    # Extract existing products sorted for user convenience
    all_products = sorted(df_raw['Description'].dropna().unique().tolist())
    
    col1, col2 = st.columns([1, 2])
    
    with col1:
        st.subheader("Enter Product Target")
        
        # Auto-complete Text input box using existing dataset items
        product_input = st.selectbox(
            "Product Name", 
            options=[""] + all_products,
            index=0,
            placeholder="Type or select an item..."
        )
        
        recommend_btn = st.button("Get Recommendations")
        
    with col2:
        st.subheader("🎯 Recommended Products")
        
        if recommend_btn:
            if not product_input:
                st.warning("Please select or type a valid Product Name first.")
            else:
                with st.spinner("Calculating recommendation vectors..."):
                    # Step 1: Filter raw interactions for the selected product's top 30 companion items
                    co_shoppers = df_raw[df_raw['Description'] == product_input]['InvoiceNo'].unique()
                    
                    if len(co_shoppers) == 0:
                        st.error("No purchase history found for this product.")
                    else:
                        # Step 2: Extract alternative item descriptions belonging to co-purchased invoices
                        related_tx = df_raw[df_raw['InvoiceNo'].isin(co_shoppers)]
                        top_companions = related_tx['Description'].value_counts().head(25).index.tolist()
                        
                        # Step 3: Run real-time matrix cross-tabulation (item-affinity collaborative filtering)
                        df_sub = df_raw[df_raw['Description'].isin(top_companions)]
                        pivot = pd.crosstab(df_sub['InvoiceNo'], df_sub['Description'])
                        corr_matrix = pivot.corr()
                        
                        if product_input in corr_matrix.columns:
                            # Drop own item from its recommendation array index to avoid self-recommendation
                            recommendations = corr_matrix[product_input].drop(index=product_input, errors='ignore')
                            recommendations = recommendations.sort_values(ascending=False).head(5)
                            
                            st.markdown(f"Customers who bought **'{product_input}'** are also highly likely to purchase:")
                            
                            # Card View Layout Generation
                            for index, (item, score) in enumerate(recommendations.items()):
                                with st.container():
                                    st.markdown(
                                        f"""
                                        <div style="background-color:#f9f9f9; padding:15px; border-radius:8px; margin-bottom:10px; border-left: 5px solid #ff4b4b;">
                                            <span style="font-weight:bold; font-size:16px; color:#333;">#{index+1} — {item}</span><br/>
                                            <span style="font-size:12px; color:#666;">Affinity Match Confidence Score: <b>{score:.2%}</b></span>
                                        </div>
                                        """, 
                                        unsafe_allow_html=True
                                    )
                        else:
                            st.info("Insufficient variance context found to calculate affinity arrays for this specific product. Try choosing another item.")