
import streamlit as st
import pandas as pd
import joblib

# Sayfa ayarları
st.set_page_config(
    page_title="Student Placement Prediction",
    page_icon="🎓",
    layout="wide"
)

# Model ve özellikleri yükle
model = joblib.load("student_placement_gb_model.pkl")
features = joblib.load("student_placement_features.pkl")

st.title("🎓 Student Placement Prediction")
st.write(
    "Öğrenci bilgilerini girerek işe yerleşme durumunu tahmin edin."
)

st.divider()

# Kullanıcı bilgileri
st.subheader("📋 Student Information")

col1, col2 = st.columns(2)

with col1:
    cgpa = st.number_input("CGPA", min_value=0.0, max_value=10.0, value=7.5)
    backlogs = st.number_input("Backlogs", min_value=0, max_value=20, value=0)
    college_tier = st.selectbox("College Tier", [1, 2, 3])
    ranking = st.selectbox(
        "University Ranking Band",
        ["Top 100", "100-300", "300+"]
    )
    internship_count = st.number_input(
        "Internship Count", min_value=0, max_value=20, value=1
    )

with col2:
    country = st.selectbox(
        "Country",
        ["Canada", "Germany", "India", "UK", "USA"]
    )

    specialization = st.selectbox(
        "Specialization",
        ["AI/ML", "Cloud", "Core CS", "Cybersecurity", "Data Science"]
    )

    industry = st.selectbox(
        "Industry",
        ["Consulting", "Finance", "Healthcare", "Manufacturing", "Other", "Tech"]
    )

    aptitude_score = st.number_input(
        "Aptitude Score", min_value=0.0, max_value=100.0, value=75.0
    )

    communication_score = st.number_input(
        "Communication Score", min_value=0.0, max_value=100.0, value=75.0
    )

internship_quality_score = st.slider(
    "Internship Quality Score", 0.0, 10.0, 7.0
)

st.divider()

# Tahmin
if st.button("Predict Placement", use_container_width=True):

    ranking_mapping = {
        "Top 100": 1,
        "100-300": 2,
        "300+": 3
    }

    input_data = pd.DataFrame([{
        "cgpa": cgpa,
        "backlogs": backlogs,
        "college_tier": college_tier,
        "university_ranking_band": ranking_mapping[ranking],
        "internship_count": internship_count,
        "aptitude_score": aptitude_score,
        "communication_score": communication_score,
        "internship_quality_score": internship_quality_score,
        "country": country,
        "specialization": specialization,
        "industry": industry
    }])

    # Kategorik değişkenleri sayısallaştır
    input_data = pd.get_dummies(
        input_data,
        columns=["country", "specialization", "industry"],
        dtype=int
    )

    # Eğitimdeki sütun sırasını ve eksik sütunları eşleştir
    input_data = input_data.reindex(
        columns=features,
        fill_value=0
    )

    prediction = model.predict(input_data)[0]

    st.subheader("📊 Prediction Result")

    if prediction == 1:
        st.success("🎉 Prediction: Student is likely to be PLACED!")
    else:
        st.warning("Prediction: Student is likely to be NOT PLACED.")
