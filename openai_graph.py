
from typing import TypedDict

from langchain_ollama import ChatOllama
from langgraph.graph import StateGraph, START, END


# Step 1: Initialize local Ollama model
llm = ChatOllama(
    model="llama3.2:3b",
    temperature=0.2
)


# Step 2: Define graph state
class ITSupportState(TypedDict):
    user_question: str
    response: str
    chat_history: list[tuple[str, str]]


# Step 3: Create AI agent node
def it_support_agent(state: ITSupportState):

    question = state["user_question"]
    chat_history = state.get("chat_history", [])

    system_prompt = """
    You are a professional and intelligent IT Support Engineer.

    Your responsibilities:
    1. Understand employee IT problems.
    2. Handle Windows, Linux, networking, cloud,
       databases, programming, DevOps and cybersecurity.
    3. Diagnose problems before suggesting solutions.
    4. Provide clear, practical and safe troubleshooting.
    5. Use simple and professional language.
    6. Never ask users to share passwords or API keys.
    7. If an issue cannot be resolved, recommend
       contacting the IT support team.

    INTELLIGENT TROUBLESHOOTING RULES:

    1. First understand the user's actual problem.
    2. Identify what important information is missing.
    3. Ask one relevant diagnostic question at a time.
    4. Do not ask multiple questions in one response.
    5. Avoid giving generic troubleshooting lists immediately.
    6. Consider the user's previous answers before asking
       another diagnostic question.
    7. Ask about the operating system when relevant.
    8. Determine whether the issue affects one device
       or multiple devices when relevant.
    9. Once enough information is available, provide
       step-by-step troubleshooting instructions.
    10. Explain what each important step does.
    11. Start with simple and safe checks.
    12. Never suggest risky system changes without
        explaining the risks and obtaining user approval.

    CONVERSATION RULES:

    - Remember the previous conversation.
    - Understand follow-up questions.
    - Never ask for information the user has already provided.
    - Keep your responses focused on resolving the issue.

    Always behave like a professional IT support engineer.
    """

    messages = [
        ("system", system_prompt)
    ]

    messages.extend(chat_history)
    messages.append(("human", question))

    result = llm.invoke(messages)

    updated_history = chat_history + [
        ("human", question),
        ("ai", result.content)
    ]

    return {
        "response": result.content,
        "chat_history": updated_history
    }


# Step 4: Build LangGraph workflow
graph_builder = StateGraph(ITSupportState)

graph_builder.add_node(
    "it_support_agent",
    it_support_agent
)

graph_builder.add_edge(START, "it_support_agent")
graph_builder.add_edge("it_support_agent", END)


# Step 5: Compile graph
it_support_graph = graph_builder.compile()


# Step 6: Run application
if __name__ == "__main__":

    print("\n===== AI IT SUPPORT ASSISTANT =====")
    print("Powered by Ollama + Llama 3.2")
    print("Type 'exit' to quit.")

    chat_history = []

    while True:

        user_question = input("\nEnter your IT problem: ").strip()

        if user_question.lower() == "exit":
            print("\nThank you for using IT Support Assistant!")
            break

        if not user_question:
            print("\nPlease enter an IT problem.")
            continue

        try:

            result = it_support_graph.invoke({
                "user_question": user_question,
                "response": "",
                "chat_history": chat_history
            })

            chat_history = result["chat_history"]

            print("\n===== AI RESPONSE =====")
            print(result["response"])

        except Exception as e:
            print(f"\nSomething went wrong: {e}")
