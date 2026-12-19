from typing import TypedDict, Annotated, List, Dict, Any, Optional, Literal, Tuple

from langchain_core.prompts import ChatPromptTemplate, SystemMessagePromptTemplate, MessagesPlaceholder
from langchain_core.runnables import RunnableConfig
from pydantic import BaseModel
from langgraph.graph import StateGraph, END
from langgraph.graph.message import add_messages
from langgraph.prebuilt import create_react_agent, tools_condition, ToolNode
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage, SystemMessage, ToolMessage
import re
import operator
from datetime import datetime
from schemas import (
    UserIntent, SessionState,
    AnswerResponse, SummarizationResponse, CalculationResponse, UpdateMemoryResponse
)
from prompts import get_intent_classification_prompt, get_chat_prompt_template, MEMORY_SUMMARY_PROMPT


# NOTE: The AgentState class is already implemented for you.  Study the
# structure to understand how state flows through the LangGraph
# workflow.  See README.md Task 2.1 for detailed explanations of
# each property.
class AgentState(TypedDict):
    """
    The agent state object
    """
    # Current conversation
    user_input: Optional[str]
    messages: Annotated[List[BaseMessage], add_messages]

    # Intent and routing
    intent: Optional[UserIntent]
    next_step: str

    # Memory and context
    conversation_summary: str
    active_documents: Optional[List[str]]

    # Current task state
    current_response: Optional[Dict[str, Any]]
    tools_used: List[str]

    # Session management
    session_id: Optional[str]
    user_id: Optional[str]

    # actions_taken: List of agent nodes executed (to be added in Task 2.6)
    actions_taken: Annotated[List[str], operator.add]


def _messages_since_last_human(messages: List[BaseMessage]) -> List[BaseMessage]:
    """Return the messages produced after the latest user request."""
    for i in range(len(messages) - 1, -1, -1):
        if isinstance(messages[i], HumanMessage):
            return list(messages[i + 1:])
    return list(messages)


def _generate_structured_response(
        response_schema: type[BaseModel],
        messages: List[BaseMessage],
        llm
):
    """
    Produce the structured response for the latest user turn.

    Structuring the whole accumulated history let the model copy fields from
    an earlier Q&A, so the latest question, final answer and this turn's tool
    results are distilled into a focused structured-output request.
    """
    last_human_index = next(
        (i for i in range(len(messages) - 1, -1, -1)
         if isinstance(messages[i], HumanMessage)),
        None,
    )
    if last_human_index is None:
        user_request = ""
        turn_messages = list(messages)
    else:
        user_request = str(messages[last_human_index].content)
        turn_messages = list(messages[last_human_index + 1:])

    final_answer = ""
    for message in reversed(turn_messages):
        if isinstance(message, AIMessage) and message.content:
            final_answer = str(message.content)
            break

    tool_results = []
    for message in turn_messages:
        if isinstance(message, ToolMessage):
            content = str(message.content)
            if len(content) > 400:
                content = content[:400] + "..."
            tool_results.append(f"- {message.name}: {content}")

    tool_section = "\n".join(tool_results) if tool_results else "(none)"
    prompt = (
        "Fill in the structured response for the assistant's latest turn. "
        "Use only the user request, the final answer and the tool results "
        "below; do not reuse content from earlier turns.\n\n"
        f"User request: {user_request}\n\n"
        f"Assistant final answer:\n{final_answer}\n\n"
        f"Tool results:\n{tool_section}"
    )

    structured_llm = llm.with_structured_output(response_schema)
    return structured_llm.invoke([HumanMessage(content=prompt)])


def invoke_react_agent(response_schema: type[BaseModel], messages: List[BaseMessage], llm, tools) -> (
Dict[str, Any], List[str]):
    llm_with_tools = llm.bind_tools(
        tools
    )

    agent = create_react_agent(
        model=llm_with_tools,  # Use the bound model
        tools=tools,
    )

    result = agent.invoke({"messages": messages})
    result["structured_response"] = _generate_structured_response(
        response_schema, result.get("messages", []), llm
    )
    tools_used = [t.name for t in result.get("messages", []) if isinstance(t, ToolMessage)]

    return result, tools_used


def _stamp_structured_response(result: Dict[str, Any]) -> Dict[str, Any]:
    """
    Replace any model-supplied timestamp with the real generation time.

    Pydantic's default_factory only runs when a field is absent, and the model
    usually fills the timestamp itself, so the value has to be set here for the
    persisted session to carry an accurate time.
    """
    structured = result.get("structured_response")
    if structured is not None and hasattr(structured, "timestamp"):
        structured.timestamp = datetime.now()
    return result


def _last_calculator_output(
        messages: List[BaseMessage]
) -> Optional[Tuple[Optional[str], float]]:
    """
    Return (expression, result) for the most recent calculator tool call.

    The expression is read from the AIMessage tool call, the result from the
    matching ToolMessage.
    """
    expression: Optional[str] = None
    for message in reversed(messages):
        if isinstance(message, AIMessage):
            for call in getattr(message, "tool_calls", None) or []:
                if call.get("name") == "calculator":
                    expression = call.get("args", {}).get("expression")
                    break
            if expression is not None:
                break

    for message in reversed(messages):
        if isinstance(message, ToolMessage) and getattr(message, "name", None) == "calculator":
            try:
                return expression, float(str(message.content).strip())
            except (TypeError, ValueError):
                return None

    return None


def _validate_calculation_result(
        result: Dict[str, Any],
        messages: List[BaseMessage],
        llm,
        tools,
        tools_used: List[str]
) -> Tuple[Dict[str, Any], List[str]]:
    """
    Check the structured calculation against the calculator tool output.

    If the model reports a result the calculator never produced, ask it once
    more with the calculator output in hand. If it is still wrong, fall back
    to the calculator's value so the recorded response stays truthful.
    """
    _stamp_structured_response(result)

    structured = result.get("structured_response")
    if structured is None:
        return result, tools_used

    calculator_output = _last_calculator_output(
        _messages_since_last_human(result.get("messages", []))
    )
    if calculator_output is None:
        return result, tools_used

    expression, calculator_result = calculator_output
    if abs(float(structured.result) - calculator_result) <= 0.01:
        return result, tools_used

    correction = SystemMessage(
        content=(
            f"The calculator returned {calculator_result} for the last "
            f"calculation, but your structured result was {structured.result}. "
            "Re-read the document values and recalculate with the calculator "
            "tool so the reported result matches the calculator exactly."
        )
    )

    retry_result, retry_tools = invoke_react_agent(
        CalculationResponse, messages + [correction], llm, tools
    )
    _stamp_structured_response(retry_result)

    retry_structured = retry_result.get("structured_response")
    retry_output = _last_calculator_output(
        _messages_since_last_human(retry_result.get("messages", []))
    )
    if (
        retry_structured is not None
        and retry_output is not None
        and abs(float(retry_structured.result) - retry_output[1]) <= 0.01
    ):
        return retry_result, retry_tools

    # Still inconsistent - trust the calculator over the model
    structured.result = calculator_result
    if expression:
        structured.expression = expression
    return result, tools_used


def classify_intent(state: AgentState, config: RunnableConfig) -> AgentState:
    """
    Classify user intent and update next_step. Also records that this
    function executed by appending "classify_intent" to actions_taken.

    Args:
        state: The current agent state.
        config: The runnable configuration containing the LLM.

    Returns:
        Updated state with intent classification, next step, and actions taken.
    """
    llm = config.get("configurable").get("llm")
    history = state.get("messages", [])

    structured_llm = llm.with_structured_output(UserIntent)

    conversation_history = "\n".join(
        [f"{type(m).__name__}: {m.content}" for m in history[-6:]]
    )

    prompt = get_intent_classification_prompt()
    formatted_prompt = prompt.format(
        user_input=state.get("user_input", ""),
        conversation_history=conversation_history if conversation_history else "No prior conversation."
    )

    intent = structured_llm.invoke(formatted_prompt)

    intent_to_step = {
        "qa": "qa_agent",
        "summarization": "summarization_agent",
        "calculation": "calculation_agent",
    }
    next_step = intent_to_step.get(intent.intent_type, "qa_agent")

    return {
        "actions_taken": ["classify_intent"],
        "intent": intent,
        "next_step": next_step,
    }


def qa_agent(state: AgentState, config: RunnableConfig) -> AgentState:
    """
    Handle Q&A tasks and record the action.
    """
    llm = config.get("configurable").get("llm")
    tools = config.get("configurable").get("tools")

    prompt_template = get_chat_prompt_template("qa")

    messages = prompt_template.invoke({
        "input": state["user_input"],
        "chat_history": [m for m in state.get("messages", []) if not isinstance(m, SystemMessage)],
    }).to_messages()

    result, tools_used = invoke_react_agent(AnswerResponse, messages, llm, tools)
    _stamp_structured_response(result)

    return {
        "messages": result.get("messages", []),
        "actions_taken": ["qa_agent"],
        "current_response": result,
        "tools_used": tools_used,
        "next_step": "update_memory",
    }


def summarization_agent(state: AgentState, config: RunnableConfig) -> AgentState:
    """
    Handle summarization tasks and record the action.

    Args:
        state: The current agent state.
        config: The runnable configuration containing the LLM and tools.

    Returns:
        Updated state with summary response, messages, tools used, and actions taken.
    """
    llm = config.get("configurable").get("llm")
    tools = config.get("configurable").get("tools")

    prompt_template = get_chat_prompt_template("summarization")

    messages = prompt_template.invoke({
        "input": state["user_input"],
        "chat_history": [m for m in state.get("messages", []) if not isinstance(m, SystemMessage)],
    }).to_messages()

    result, tools_used = invoke_react_agent(SummarizationResponse, messages, llm, tools)
    _stamp_structured_response(result)

    return {
        "messages": result.get("messages", []),
        "actions_taken": ["summarization_agent"],
        "current_response": result,
        "tools_used": tools_used,
        "next_step": "update_memory",
    }


def calculation_agent(state: AgentState, config: RunnableConfig) -> AgentState:
    """
    Handle calculation tasks and record the action.

    Args:
        state: The current agent state.
        config: The runnable configuration containing the LLM and tools.

    Returns:
        Updated state with calculation response, messages, tools used, and actions taken.
    """
    llm = config.get("configurable").get("llm")
    tools = config.get("configurable").get("tools")

    prompt_template = get_chat_prompt_template("calculation")

    messages = prompt_template.invoke({
        "input": state["user_input"],
        "chat_history": [m for m in state.get("messages", []) if not isinstance(m, SystemMessage)],
    }).to_messages()

    result, tools_used = invoke_react_agent(CalculationResponse, messages, llm, tools)
    result, tools_used = _validate_calculation_result(
        result, messages, llm, tools, tools_used
    )

    return {
        "messages": result.get("messages", []),
        "actions_taken": ["calculation_agent"],
        "current_response": result,
        "tools_used": tools_used,
        "next_step": "update_memory",
    }


def update_memory(state: AgentState, config: RunnableConfig) -> AgentState:
    """
    Update conversation memory and record the action.

    Args:
        state: The current agent state.
        config: The runnable configuration containing the LLM.

    Returns:
        Updated state with conversation summary, active documents, and next step.
    """
    llm = config.get("configurable").get("llm")

    prompt_with_history = ChatPromptTemplate.from_messages([
        SystemMessagePromptTemplate.from_template(MEMORY_SUMMARY_PROMPT),
        MessagesPlaceholder("chat_history"),
    ]).invoke({
        "chat_history": [m for m in state.get("messages", []) if not isinstance(m, SystemMessage)],
    })

    structured_llm = llm.with_structured_output(UpdateMemoryResponse)

    response = structured_llm.invoke(prompt_with_history)

    active_docs = state.get("active_documents", [])
    if hasattr(response, "document_ids") and response.document_ids:
        active_docs = list(set(active_docs + response.document_ids))

    return {
        "conversation_summary": response.summary,
        "active_documents": active_docs,
        "next_step": "end",
        "actions_taken": ["update_memory"],
    }


def should_continue(state: AgentState) -> str:
    """Router function that determines the next node based on intent classification."""
    return state.get("next_step", "end")


def create_workflow(llm, tools):
    """
    Creates the LangGraph workflow with all agent nodes and routing.
    Compiles the workflow with an InMemorySaver checkpointer to persist state.

    Args:
        llm: The language model instance.
        tools: The list of tools available to the agents.

    Returns:
        A compiled LangGraph workflow.
    """
    from langgraph.checkpoint.memory import MemorySaver

    workflow = StateGraph(AgentState)

    workflow.add_node("classify_intent", classify_intent)
    workflow.add_node("qa_agent", qa_agent)
    workflow.add_node("summarization_agent", summarization_agent)
    workflow.add_node("calculation_agent", calculation_agent)
    workflow.add_node("update_memory", update_memory)

    workflow.set_entry_point("classify_intent")
    workflow.add_conditional_edges(
        "classify_intent",
        should_continue,
        {
            "qa_agent": "qa_agent",
            "summarization_agent": "summarization_agent",
            "calculation_agent": "calculation_agent",
            "end": END,
        }
    )

    workflow.add_edge("qa_agent", "update_memory")
    workflow.add_edge("summarization_agent", "update_memory")
    workflow.add_edge("calculation_agent", "update_memory")
    workflow.add_edge("update_memory", END)

    return workflow.compile(checkpointer=MemorySaver())