import streamlit as st
import os
from dotenv import load_dotenv
from crewai import Agent, Task, Crew
from crewai.llm import LLM

# Load environment variables
load_dotenv()

# --- Page Config ---
st.set_page_config(page_title="AI Elite Fitness Coach", page_icon="🏋️", layout="wide")

st.title("🏋️ AI Elite Fitness Coach")
st.markdown("Your personalized multi-agent transformation pipeline.")

# --- Sidebar: User Data Collection ---
with st.sidebar:
    st.header("👤 User Profile")
    gender = st.selectbox("Gender", ["Male", "Female", "Other"])
    age = st.number_input("Age", min_value=10, max_value=100, value=25)
    height = st.text_input("Height (cm/in)", placeholder="e.g. 175cm")
    weight = st.text_input("Current Weight (kg/lb)", placeholder="e.g. 80kg")
    
    st.header("🎯 Transformation Goal")
    user_goal = st.selectbox("Select Goal", ["Weight Loss", "Weight Gain", "Muscle Building", "General Fitness"])
    
    st.header("🍎 Lifestyle")
    activity_level = st.select_slider("Activity Level", options=["Sedentary", "Lightly Active", "Very Active"])
    dietary_pref = st.selectbox("Diet Preference", ["None", "Vegan", "Keto", "Vegetarian", "No-Dairy"])
    sleep_hours = st.number_input("Avg Sleep (Hours)", 4, 12, 7)

# --- Main Window: Medical Screening ---
st.subheader("🏥 Health & Safety Screening")
col1, col2 = st.columns(2)

with col1:
    heart_issues = st.radio("Heart conditions or chest pain?", ["No", "Yes"])
    joint_pain = st.radio("Joint/Muscle pain that limits movement?", ["No", "Yes"])
    surgeries = st.text_input("Recent surgeries (last 12 months)", "None")

with col2:
    chronic_conditions = st.text_input("Chronic conditions (Asthma, Diabetes, etc.)", "None")
    medications = st.text_input("Current medications", "None")

# --- Agent Logic Setup ---
if st.button("🚀 Generate My Transformation Plan"):
    if not height or not weight:
        st.error("Please provide your Height and Weight in the sidebar.")
    else:
        with st.status("🤖 Agents are collaborating on your plan...", expanded=True) as status:
            
            # Setup LLM
            llm = LLM(
                model="gemini-2.5-flash",
                google_api_key=os.getenv("GEMINI_API_KEY"),
                temperature=0.3 
            )

            # Define Agents
            intake_agent = Agent(
                role="Fitness Intake Specialist",
                goal="Establish safe training boundaries based on biometrics.",
                backstory="Specialist in exercise science and medical screening.",
                llm=llm, verbose=True
            )
            trainer_agent = Agent(
                role="Medical-Aware Personal Trainer",
                goal="Create a modified 7-day workout plan.",
                backstory="Expert in adaptive fitness and injury prevention.",
                llm=llm, verbose=True
            )
            nutritionist_agent = Agent(
                role="Clinical Nutritionist",
                goal="Design a safe diet and lifestyle plan.",
                backstory="Certified dietician focused on medical compatibility.",
                llm=llm, verbose=True
            )

            user_profile = f"Goal: {user_goal}, Age: {age}, Gender: {gender}, H: {height}, W: {weight}, Heart: {heart_issues}, Pain: {joint_pain}, Surg: {surgeries}, Meds: {medications}, Chronic: {chronic_conditions}, Activity: {activity_level}, Diet: {dietary_pref}"

            # Tasks
            t1 = Task(description=f"Analyze safety for: {user_profile}. Calculate TDEE.", expected_output="Safety report.", agent=intake_agent)
            t2 = Task(description="Design 7-day workout plan.", expected_output="Workout schedule.", agent=trainer_agent)
            t3 = Task(description="Create meal plan and lifestyle tips.", expected_output="Nutrition guide.", agent=nutritionist_agent)

            # Crew
            crew = Crew(agents=[intake_agent, trainer_agent, nutritionist_agent], tasks=[t1, t2, t3])
            
            result = crew.kickoff()
            status.update(label="✅ Plan Generated!", state="complete", expanded=False)

        # Display Result
        st.divider()
        st.header("✨ Your Custom Transformation Plan")
        st.markdown(result)
        
        # Download Button
        st.download_button("Download Plan as Text", str(result), file_name="fitness_plan.txt")