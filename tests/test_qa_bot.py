from unittest.mock import patch, MagicMock
from src.qa_bot import QABot


def test_qa_bot_returns_answer_and_contexts():
    mock_response = MagicMock()
    mock_response.choices = [MagicMock()]
    mock_response.choices[0].message.content = "Список создаётся через []."

    with patch("src.qa_bot.OpenAI") as MockOpenAI:
        mock_client = MockOpenAI.return_value
        mock_client.chat.completions.create.return_value = mock_response

        bot = QABot()
        result = bot.ask("Как создать список?")

    assert "answer" in result
    assert "contexts" in result
    assert isinstance(result["answer"], str)
    assert isinstance(result["contexts"], list)
    assert len(result["answer"]) > 0