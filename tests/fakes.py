"""Fakes shared by the tests. None of them make a network call."""


class FakeBedrock:
    """Stands in for the boto3 bedrock-runtime client: records each request, returns stored replies in order."""

    def __init__(self, *responses):
        self.responses = list(responses)
        self.requests = []

    def converse(self, **request):
        self.requests.append(request)
        return self.responses.pop(0)


def converse_response(content, stop_reason="end_turn", input_tokens=10, output_tokens=5, latency_ms=100):
    """A reply in the shape the Converse API returns."""
    return {
        "output": {"message": {"role": "assistant", "content": content}},
        "stopReason": stop_reason,
        "usage": {"inputTokens": input_tokens, "outputTokens": output_tokens, "totalTokens": input_tokens + output_tokens},
        "metrics": {"latencyMs": latency_ms},
    }
