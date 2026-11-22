
from typing import TypedDict

from langgraph.graph import StateGraph, START, END


# Step 1: Define the graph state
class ITSupportState(TypedDict):
    user_question: str
    response: str


# Step 2: Create a node
def it_support_agent(state: ITSupportState):

    question = state["user_question"]

    answer = (
        f"Welcome to IT Support!\n"
        f"You asked: {question}\n"
        f"Our IT team is ready to help you."
    )

    return {"response": answer}


# Step 3: Create the graph
graph_builder = StateGraph(ITSupportState)

# Step 4: Add node
graph_builder.add_node("it_support_agent", it_support_agent)

# Step 5: Connect nodes
graph_builder.add_edge(START, "it_support_agent")
graph_builder.add_edge("it_support_agent", END)

# Step 6: Compile graph
it_support_graph = graph_builder.compile()


# Step 7: Execute graph
if __name__ == "__main__":

    user_input = input("Enter your IT support question: ")

    result = it_support_graph.invoke({
        "user_question": user_input,
        "response": ""
    })

    print("\nAI IT SUPPORT RESPONSE:")
    print(result["response"])
