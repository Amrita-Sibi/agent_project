from crewai import Agent, Task, Crew
from crewai.llm import LLM
import os
from dotenv import load_dotenv

load_dotenv()

# -----------------------------
# LLM CONFIGURATION
# -----------------------------
llm = LLM(
    model="gemini-2.5-flash",  # Using 1.5-flash for reliability
    google_api_key=os.getenv("GEMINI_API_KEY"),
    temperature=0.3 
)

# -----------------------------
# FITNESS AGENTS
# -----------------------------

intake_agent = Agent(
    role="Fitness Intake & Safety Specialist",
    goal="Analyze user biometric and medical data to establish safe training boundaries.",
    backstory="""You are a specialist in exercise science and medical screening. 
    Your job is to identify potential contraindications to exercise (like heart issues or recent surgeries) 
    and set the 'safety baseline' for the other agents.""",
    llm=llm,
    verbose=True
)

trainer_agent = Agent(
    role="Medical-Aware Personal Trainer",
    goal="Create a highly effective 7-day workout plan that respects all physical limitations.",
    backstory="""You are an expert trainer who specializes in adaptive fitness. 
    You know how to modify high-intensity routines for users with joint pain, 
    asthma, or cardiovascular concerns without losing effectiveness.""",
    llm=llm,
    verbose=True
)

nutritionist_agent = Agent(
    role="Clinical Nutritionist & Lifestyle Coach",
    goal="Design a safe, effective diet and lifestyle plan tailored to medical needs.",
    backstory="""You are a certified dietician. You ensure meal plans manage blood sugar, 
    blood pressure, and inflammation while optimizing recovery through sleep and hydration.""",
    llm=llm,
    verbose=True
)

# -----------------------------
# COMPREHENSIVE DATA COLLECTION
# -----------------------------

print("\n🏋️  WELCOME TO YOUR AI ELITE FITNESS COACH 🏋️")
print("-" * 45)

# Basic Metrics
height = input("Height (cm/in): ")
weight = input("Current Weight (kg/lb): ")
age = input("Age: ")

# Goal Selection
print("\nGoals: 1. Weight Loss | 2. Weight Gain | 3. Muscle Building | 4. General Fitness")
goal_choice = input("Select your goal (1-4): ")
goals = {"1": "Weight Loss", "2": "Weight Gain", "3": "Muscle Building", "4": "General Fitness"}
user_goal = goals.get(goal_choice, "General Fitness")
gender=input("\nEnter gender (female/Male):")

# --- MEDICAL & LIFESTYLE SCREENING ---
print("\n--- HEALTH & SAFETY SCREENING ---")
heart_issues = input("Any history of heart conditions or chest pain? (Yes/No): ")
joint_pain = input("Any bone, joint, or muscle pain that limits movement? (Yes/No): ")
surgeries = input("Any recent surgeries (last 12 months)? (If yes, specify): ")
medications = input("Are you currently taking any medications? (If yes, specify): ")
chronic_conditions = input("Any chronic conditions (Diabetes, Asthma, High BP, etc.)?: ")

print("\n--- LIFESTYLE & PREFERENCES ---")
activity_level = input("Current activity level (Sedentary / Lightly Active / Very Active): ")
sleep_hours = input("Average hours of sleep per night: ")
dietary_pref = input("Dietary preferences (Vegan, Keto, No-Dairy, etc.): ")


user_profile = f"""
USER PROFILE:
- Goal: {user_goal}
- Metrics: {height} height, {weight} weight, {age} years old.
- Gender: {gender}
- Activity Level: {activity_level}
- Heart Conditions: {heart_issues}
- Joint/Muscle Pain: {joint_pain}
- Recent Surgeries: {surgeries}
- Medications: {medications}
- Chronic Conditions: {chronic_conditions}
- Sleep: {sleep_hours} hours/night
- Diet Preference: {dietary_pref}
"""

# -----------------------------
# UPDATED TASKS
# -----------------------------

analysis_task = Task(
    description=f"Analyze the following user profile with a focus on SAFETY FIRST: {user_profile}. "
                "Calculate TDEE and identify any exercises or foods that MUST be avoided due to medical conditions.",
    expected_output="A safety report, calorie/macro targets, and a list of contraindicated activities.",
    agent=intake_agent
)

workout_task = Task(
    description="Design a 7-day workout plan. If the user has joint pain or heart issues, "
                "substitute high-impact exercises with low-impact alternatives.",
    expected_output="A detailed 7-day workout schedule with safety modifications.",
    agent=trainer_agent
)

diet_lifestyle_task = Task(
    description=f"Create a 7-day meal plan based on {dietary_pref}. Also include lifestyle 'prescriptions' "
                "for sleep and hydration based on the user's current habits.",
    expected_output="A full Nutrition & Lifestyle Guide with daily meal breakdown.",
    agent=nutritionist_agent
)

# -----------------------------
# EXECUTION
# -----------------------------

fitness_crew = Crew(
    agents=[intake_agent, trainer_agent, nutritionist_agent],
    tasks=[analysis_task, workout_task, diet_lifestyle_task],
    verbose=True,
    tracing=True
)

print("\n🚀 Your Coach is analyzing your health data and building your plan...\n")
result = fitness_crew.kickoff()

print("\n" + "="*60)
print("✨ YOUR PROFESSIONAL FITNESS & HEALTH TRANSFORMATION PLAN ✨")
print("="*60)
print(result)