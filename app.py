import streamlit as st
import joblib
import pandas as pd

# 1. 저장된 모델과 번역기 불러오기
model = joblib.load('web_model.pkl')
encoder = joblib.load('encoder.pkl')

st.title("⚽ 축구선수 유망주 판독기 (Real)")
st.write("키, 몸무게 등을 바꾸면 결과가 실시간으로 변합니다!")

# 2. 사이드바에서 정보 입력받기
st.sidebar.header("선수 스펙 입력")

age = st.sidebar.slider("나이 (Age)", 15, 40, 20)
height = st.sidebar.slider("키 (Height)", 150, 210, 180) # 150으로 낮춰서 테스트해보세요!
weight = st.sidebar.slider("몸무게 (Weight)", 50, 110, 75)

# 포지션 선택 (번역기가 알고 있는 목록 중에서만 선택 가능)
position_options = encoder.classes_
position = st.sidebar.selectbox("포지션", position_options)

# 3. 예측하기
if st.button("결과 확인"):
    # (1) 입력받은 포지션을 숫자로 변환 (번역기 사용)
    # 예: "GK" -> 5
    position_encoded = encoder.transform([position])[0]
    
    # (2) 모델에 넣을 데이터 만들기 (학습할 때와 똑같은 모양으로!)
    input_data = pd.DataFrame([[age, height, weight, position_encoded]], 
                              columns=['Age', 'Height', 'Weight', 'Position'])
    
    # (3) 진짜 예측 수행
    prediction = model.predict(input_data)[0]
    probability = model.predict_proba(input_data)[0][1] # 유망주 1일 확률
    
    # 4. 결과 보여주기
    st.write("---")
    if prediction == 1:
        st.success(f"🎉 **유망주입니다!** (확률: {probability*100:.1f}%)")
        st.balloons()
    else:
        st.error(f"😭 **아쉽지만 유망주가 아닙니다.** (확률: {probability*100:.1f}%)")
        st.write("조금 더 노력해봅시다!")