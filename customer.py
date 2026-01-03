
# python src/crewagent/customer.py

from crewai import Agent, Task, Crew
from crewai.llm import LLM
from crewai_tools import TavilySearchTool
import os
from dotenv import load_dotenv

# Load keys from .env file
load_dotenv()

# -----------------------------
# LLM CONFIGURATION
# -----------------------------
# Note: Using gemini-1.5-flash for stability as it's the current standard
llm = LLM(
    model="gemini-2.5-flash",
    google_api_key=os.getenv("GEMINI_API_KEY"),
    temperature=0.3
)

# -----------------------------
# CUSTOMER SUPPORT TOOLS
# -----------------------------
search_tool = TavilySearchTool(
    tavily_api_key=os.getenv("TAVILY_API_KEY"),
    max_results=5
)

# -----------------------------
# SUPPORT AGENTS
# -----------------------------

# 1. The Researcher: Finds technical solutions
support_specialist = Agent(
    role="Technical Support Specialist",
    goal="Find the most accurate solution for the customer's problem",
    backstory="""You are a senior support engineer. You excel at searching through 
    technical documentation and community forums to find troubleshooting steps.""",
    tools=[search_tool],
    llm=llm,
    verbose=True
)

# 2. The Writer: Drafts the human-friendly email
response_writer = Agent(
    role="Customer Communications Strategist",
    goal="Draft an empathetic and clear response based on technical research",
    backstory="""You specialize in customer service. You know how to take complex 
    technical fixes and explain them in a way that is polite and easy to understand.""",
    llm=llm,
    verbose=True
)

# 3. The Reviewer: Checks for quality and brand voice
qa_reviewer = Agent(
    role="Quality Assurance Manager",
    goal="Ensure the final response is error-free, helpful, and polite",
    backstory="""You are a perfectionist. You ensure that every email sent to a 
    customer is professional, correctly formatted, and actually solves the issue.""",
    llm=llm,
    verbose=True
)

# -----------------------------
# SUPPORT PIPELINE LOOP
# -----------------------------

print("\n🎧 Customer Support System Initialized (type 'exit' to quit)\n")

while True:
    customer_ticket = input("Describe the customer issue: ").strip()

    if customer_ticket.lower() in ("exit", "quit"):
        print("Shutting down support system...")
        break

    if not customer_ticket:
        print("⚠ Please enter a customer problem description.\n")
        continue

    # -----------------------------
    # SUPPORT TASKS
    # -----------------------------

    research_ticket_task = Task(
        description=f"""
        Investigate the following customer issue: "{customer_ticket}"
        Find technical steps to solve it. If it involves a specific error, find the fix.
        """,
        expected_output="A list of technical troubleshooting steps.",
        agent=support_specialist
    )

    draft_response_task = Task(
        description="""
        Using the research provided, draft a response to the customer.
        - Start with an empathetic opening (e.g., "I understand how frustrating it is...").
        - List the troubleshooting steps clearly.
        - End with a polite closing.
        """,
        expected_output="A full draft of the customer support email.",
        agent=response_writer
    )

    final_qa_task = Task(
        description="""
        Review the drafted email. 
        - Check for grammar and spelling.
        - Ensure the tone is helpful and not robotic.
        - Verify that the steps match the technical research.
        """,
        expected_output="A final, polished version of the email ready for sending.",
        agent=qa_reviewer
    )

    # -----------------------------
    # CREW EXECUTION
    # -----------------------------

    support_crew = Crew(
        agents=[support_specialist, response_writer, qa_reviewer],
        tasks=[research_ticket_task, draft_response_task, final_qa_task],
        verbose=False # Set to True if you want to see the detailed "thinking" process
    )

    print("\nProcessing Support Ticket...\n")
    result = support_crew.kickoff()

    print("\n✅ FINAL CUSTOMER RESPONSE:\n")
    print(result)
    print("\n" + "="*60 + "\n")