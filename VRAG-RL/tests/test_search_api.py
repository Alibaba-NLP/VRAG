from types import SimpleNamespace
from unittest.mock import Mock, patch

from requests import Response

from vrag_agent.generation import LLMGenerationManager


def test_rollout_supports_post_only_image_search():
    manager = LLMGenerationManager.__new__(LLMGenerationManager)
    manager.config = SimpleNamespace(search_url="http://localhost:8001/search")
    predictions = ["<search>a</search>", "<answer>b</answer>", "<search>c</search>"]
    images = [[{"idx": 0, "image_file": "a.png"}], []]
    response = Mock()
    response.json.return_value = images
    rejected = Response()
    rejected.status_code = 405
    rejected._content = b'{"detail":"Method Not Allowed"}'
    with patch("vrag_agent.generation.requests.get", return_value=rejected), \
            patch("vrag_agent.generation.requests.post", return_value=response) as post:
        observations, dones = manager.execute_predictions(predictions, "", [True] * 3)
    post.assert_called_once_with(
        manager.config.search_url, json={"queries": ["a", "c"], "vrag_ret": True}
    )
    assert observations == [images[0], "", []]
    assert dones == [0, 1, 0]


def test_rollout_keeps_legacy_get_search():
    manager = LLMGenerationManager.__new__(LLMGenerationManager)
    manager.config = SimpleNamespace(search_url="http://example.test/search")
    response = Mock(status_code=200)
    response.json.return_value = [[]]
    with patch("vrag_agent.generation.requests.get", return_value=response), \
            patch("vrag_agent.generation.requests.post") as post:
        assert manager.execute_predictions(["<search>a</search>"], "", [True]) == ([[]], [0])
    post.assert_not_called()
