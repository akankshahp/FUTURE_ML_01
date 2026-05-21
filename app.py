import streamlit as st
import pandas as pd
import plotly.express as px
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error

st.set_page_config(
    page_title="FUTURE_ML_01",
    layout="wide"
)

# DARK UI CSS
st.markdown("""
<style>

.main {
    background-color: #0F172A;
    color: white;
}

.stApp {
    background-color: #0F172A;
}

h1, h2, h3 {
    color: #F8FAFC;
}

div[data-testid="metric-container"] {
    background-color: #1E293B;
    padding: 20px;
    border-radius: 15px;
    border: 1px solid #38BDF8;
}

</style>
""", unsafe_allow_html=True)

st.title("📊 Sales & Demand Forecasting for Businesses")

uploaded_file = st.file_uploader(
    "Upload Sales Dataset",
    type=['csv']
)

if uploaded_file:

    df = pd.read_csv(uploaded_file, encoding='latin1')

    df = df.dropna()
    df = df.drop_duplicates()

    df['Order Date'] = pd.to_datetime(df['Order Date'])

    df['Year'] = df['Order Date'].dt.year
    df['Month'] = df['Order Date'].dt.month
    df['Day'] = df['Order Date'].dt.day
    df['Quarter'] = df['Order Date'].dt.quarter
    df['Weekday'] = df['Order Date'].dt.weekday

    st.subheader("📂 Dataset Preview")
    st.dataframe(df.head())

    total_sales = int(df['Sales'].sum())

    avg_sales = int(df['Sales'].mean())

    best_month = df.groupby(
        'Month'
    )['Sales'].sum().idxmax()

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "💰 Total Revenue",
        f"₹{total_sales}"
    )

    col2.metric(
        "📈 Average Sales",
        f"₹{avg_sales}"
    )

    col3.metric(
        "🏆 Best Sales Month",
        best_month
    )

    monthly_sales = df.groupby(
        'Month'
    )['Sales'].sum().reset_index()

    fig = px.line(
        monthly_sales,
        x='Month',
        y='Sales',
        markers=True,
        template='plotly_dark',
        title='Monthly Sales Trend'
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    X = df[
        ['Year', 'Month', 'Day', 'Quarter', 'Weekday']
    ]

    y = df['Sales']

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42
    )

    model = RandomForestRegressor(
        n_estimators=200,
        random_state=42
    )

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    mae = mean_absolute_error(
        y_test,
        predictions
    )

    st.subheader("🤖 Forecast Performance")

    st.success(f"Mean Absolute Error: {mae}")

    prediction_df = pd.DataFrame({
        'Actual Sales': y_test.values,
        'Predicted Sales': predictions
    })

    fig2 = px.line(
        prediction_df.head(100),
        template='plotly_dark',
        title='Actual vs Predicted Sales'
    )

    st.plotly_chart(
        fig2,
        use_container_width=True
    )

    st.subheader("🧠 AI Business Insights")

    st.info("""
    ✔ Sales increase significantly during peak months.

    ✔ Forecasting helps reduce inventory losses.

    ✔ Seasonal demand patterns improve staffing plans.

    ✔ Future sales predictions support better business decisions.
    """)