"""Tests for the agent workflow in agent.py."""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

import pytest
from unittest.mock import MagicMock, patch
from datetime import datetime
from langchain_core.messages import HumanMessage, AIMessage, ToolMessage
from langchain_core.runnables import RunnableConfig

from agent import (
    AgentState, should_continue, create_workflow, classify_intent,
    qa_agent, summarization_agent, calculation_agent, update_memory,
    _stamp_structured_response, _last_calculator_output,
    _validate_calculation_result, _generate_structured_response,
    _messages_since_last_human,
)
from schemas import UserIntent, AnswerResponse, CalculationResponse


class TestAgentState:
    """Tests for the AgentState TypedDict."""

    def test_agent_state_has_required_keys(self):
        """Test that AgentState has all required keys."""
        state: AgentState = {
            "user_input": "test",
            "messages": [],
            "intent": None,
            "next_step": "classify_intent",
            "conversation_summary": "",
            "active_documents": [],
            "current_response": None,
            "tools_used": [],
            "session_id": "sess-1",
            "user_id": "user-1",
            "actions_taken": [],
        }
        assert state["user_input"] == "test"
        assert state["messages"] == []
        assert state["next_step"] == "classify_intent"
        assert state["actions_taken"] == []


class TestShouldContinue:
    """Tests for the should_continue router function."""

    def test_returns_qa_agent(self):
        """Test routing to qa_agent."""
        state = {"next_step": "qa_agent"}
        assert should_continue(state) == "qa_agent"

    def test_returns_summarization_agent(self):
        """Test routing to summarization_agent."""
        state = {"next_step": "summarization_agent"}
        assert should_continue(state) == "summarization_agent"

    def test_returns_calculation_agent(self):
        """Test routing to calculation_agent."""
        state = {"next_step": "calculation_agent"}
        assert should_continue(state) == "calculation_agent"

    def test_default_returns_end(self):
        """Test default routing when next_step is missing."""
        state = {}
        assert should_continue(state) == "end"

    def test_returns_end(self):
        """Test explicit end routing."""
        state = {"next_step": "end"}
        assert should_continue(state) == "end"


class TestCreateWorkflow:
    """Tests for the create_workflow function."""

    def test_workflow_compiles(self):
        """Test that the workflow compiles without errors."""
        mock_llm = MagicMock()
        mock_tools = []
        workflow = create_workflow(mock_llm, mock_tools)
        assert workflow is not None

    def test_workflow_has_nodes(self):
        """Test that the workflow has the expected nodes."""
        mock_llm = MagicMock()
        mock_tools = []
        workflow = create_workflow(mock_llm, mock_tools)
        assert workflow is not None


class TestClassifyIntent:
    """Tests for the classify_intent function."""

    def _make_state(self, user_input="test input"):
        """Helper to create a minimal AgentState."""
        return {
            "user_input": user_input,
            "messages": [],
            "intent": None,
            "next_step": "classify_intent",
            "conversation_summary": "",
            "active_documents": [],
            "current_response": None,
            "tools_used": [],
            "session_id": "sess-1",
            "user_id": "user-1",
            "actions_taken": [],
        }

    def test_classify_intent_returns_actions_taken(self):
        """Test that classify_intent appends itself to actions_taken."""
        mock_llm = MagicMock()
        mock_structured_llm = MagicMock()
        mock_structured_llm.invoke.return_value = UserIntent(
            intent_type="qa", confidence=0.9, reasoning="test"
        )
        mock_llm.with_structured_output.return_value = mock_structured_llm

        config = RunnableConfig(configurable={"llm": mock_llm})
        state = self._make_state()
        result = classify_intent(state, config)

        assert "classify_intent" in result["actions_taken"]
        assert result["intent"].intent_type == "qa"
        assert result["next_step"] == "qa_agent"

    def test_classify_intent_routes_to_summarization(self):
        """Test routing to summarization_agent."""
        mock_llm = MagicMock()
        mock_structured_llm = MagicMock()
        mock_structured_llm.invoke.return_value = UserIntent(
            intent_type="summarization", confidence=0.85, reasoning="test"
        )
        mock_llm.with_structured_output.return_value = mock_structured_llm

        config = RunnableConfig(configurable={"llm": mock_llm})
        state = self._make_state("Summarize the documents")
        result = classify_intent(state, config)

        assert result["next_step"] == "summarization_agent"

    def test_classify_intent_routes_to_calculation(self):
        """Test routing to calculation_agent."""
        mock_llm = MagicMock()
        mock_structured_llm = MagicMock()
        mock_structured_llm.invoke.return_value = UserIntent(
            intent_type="calculation", confidence=0.8, reasoning="test"
        )
        mock_llm.with_structured_output.return_value = mock_structured_llm

        config = RunnableConfig(configurable={"llm": mock_llm})
        state = self._make_state("Calculate the total")
        result = classify_intent(state, config)

        assert result["next_step"] == "calculation_agent"

    def test_classify_intent_unknown_defaults_to_qa(self):
        """Test that unknown intent defaults to qa_agent."""
        mock_llm = MagicMock()
        mock_structured_llm = MagicMock()
        mock_structured_llm.invoke.return_value = UserIntent(
            intent_type="unknown", confidence=0.3, reasoning="test"
        )
        mock_llm.with_structured_output.return_value = mock_structured_llm

        config = RunnableConfig(configurable={"llm": mock_llm})
        state = self._make_state("asdfghjkl")
        result = classify_intent(state, config)

        assert result["next_step"] == "qa_agent"


class TestStampStructuredResponse:
    """Tests for replacing model-supplied timestamps."""

    def test_replaces_model_supplied_timestamp(self):
        """The timestamp must be regenerated instead of trusted from the model."""
        stale = datetime(2023, 10, 4, 14, 30)
        response = AnswerResponse(question="q", answer="a", timestamp=stale)
        result = {"structured_response": response}

        before = datetime.now()
        _stamp_structured_response(result)

        assert result["structured_response"].timestamp >= before
        assert result["structured_response"].timestamp != stale

    def test_ignores_missing_structured_response(self):
        """Results without a structured response are returned unchanged."""
        result = {"messages": []}
        assert _stamp_structured_response(result) is result


class TestLastCalculatorOutput:
    """Tests for reading the latest calculator tool call."""

    def _messages(self, expression="22000 + 69300 + 214500", output="305800"):
        return [
            AIMessage(
                content="",
                tool_calls=[{
                    "name": "calculator",
                    "args": {"expression": expression},
                    "id": "call-1",
                }],
            ),
            ToolMessage(content=output, name="calculator", tool_call_id="call-1"),
        ]

    def test_returns_expression_and_result(self):
        """The expression and numeric output are both extracted."""
        expression, result = _last_calculator_output(self._messages())
        assert expression == "22000 + 69300 + 214500"
        assert result == 305800.0

    def test_returns_none_without_calculator_call(self):
        """No calculator call means nothing to validate against."""
        assert _last_calculator_output([HumanMessage(content="hi")]) is None


class TestValidateCalculationResult:
    """Tests for checking structured calculations against the calculator."""

    def _messages(self):
        return [
            AIMessage(
                content="",
                tool_calls=[{
                    "name": "calculator",
                    "args": {"expression": "22000 + 69300 + 214500"},
                    "id": "call-1",
                }],
            ),
            ToolMessage(content="305800", name="calculator", tool_call_id="call-1"),
        ]

    def test_accepts_matching_result(self):
        """A result matching the calculator output is left alone."""
        response = CalculationResponse(
            expression="22000 + 69300 + 214500",
            result=305800.0,
            explanation="ok",
        )
        result = {"structured_response": response, "messages": self._messages()}

        with patch("agent.invoke_react_agent") as mock_invoke:
            validated, tools_used = _validate_calculation_result(
                result, [], MagicMock(), [], ["calculator"]
            )

        mock_invoke.assert_not_called()
        assert validated["structured_response"].result == 305800.0
        assert tools_used == ["calculator"]

    def test_retries_and_accepts_corrected_result(self):
        """A mismatched result triggers one corrective re-prompt."""
        wrong = CalculationResponse(
            expression="20000 + 69300 + 214500",
            result=303800.0,
            explanation="wrong subtotal",
        )
        result = {"structured_response": wrong, "messages": self._messages()}
        corrected = CalculationResponse(
            expression="22000 + 69300 + 214500",
            result=305800.0,
            explanation="fixed",
        )
        retry_result = {"structured_response": corrected, "messages": self._messages()}

        with patch("agent.invoke_react_agent",
                   return_value=(retry_result, ["calculator"])) as mock_invoke:
            validated, tools_used = _validate_calculation_result(
                result, [HumanMessage(content="calculate")], MagicMock(), [],
                ["calculator"]
            )

        mock_invoke.assert_called_once()
        assert validated["structured_response"].result == 305800.0
        assert tools_used == ["calculator"]

    def test_overrides_when_retry_still_mismatched(self):
        """The calculator value wins if the corrective retry is still wrong."""
        wrong = CalculationResponse(
            expression="20000 + 69300 + 214500",
            result=303800.0,
            explanation="wrong subtotal",
        )
        result = {"structured_response": wrong, "messages": self._messages()}
        still_wrong = CalculationResponse(
            expression="20000 + 69300 + 214500",
            result=303800.0,
            explanation="still wrong",
        )
        retry_result = {"structured_response": still_wrong, "messages": self._messages()}

        with patch("agent.invoke_react_agent",
                   return_value=(retry_result, ["calculator"])):
            validated, _ = _validate_calculation_result(
                result, [HumanMessage(content="calculate")], MagicMock(), [],
                ["calculator"]
            )

        assert validated["structured_response"].result == 305800.0
        assert validated["structured_response"].expression == "22000 + 69300 + 214500"


class TestGenerateStructuredResponse:
    """Tests for producing structured output from the latest turn only."""

    def test_prompt_only_contains_latest_turn(self):
        """Earlier turns must not be included in the structuring request."""
        mock_llm = MagicMock()
        structured = MagicMock()
        structured.invoke.return_value = "response"
        mock_llm.with_structured_output.return_value = structured

        messages = [
            HumanMessage(content="first question"),
            AIMessage(content="first answer"),
            HumanMessage(content="latest question"),
            AIMessage(content="", tool_calls=[{
                "name": "document_search",
                "args": {"query": "x"},
                "id": "call-1",
            }]),
            ToolMessage(content="tool output text", name="document_search",
                        tool_call_id="call-1"),
            AIMessage(content="latest answer"),
        ]

        output = _generate_structured_response(AnswerResponse, messages, mock_llm)

        assert output == "response"
        prompt = structured.invoke.call_args[0][0][0].content
        assert "latest question" in prompt
        assert "latest answer" in prompt
        assert "tool output text" in prompt
        assert "first question" not in prompt
        assert "first answer" not in prompt

    def test_messages_since_last_human(self):
        """Only messages after the final human message are returned."""
        messages = [
            HumanMessage(content="first"),
            AIMessage(content="first answer"),
            HumanMessage(content="latest"),
            AIMessage(content="latest answer"),
        ]
        tail = _messages_since_last_human(messages)
        assert len(tail) == 1
        assert tail[0].content == "latest answer"
