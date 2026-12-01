
import os

from src.utils.llm.models.gcp import load_gcp_settings

from src.utils.llm.models.data import ModelResponse



# Map of Claude model names to their Vertex AI model names
claude_vertex_model_mapping = {
    "claude-3-haiku": "claude-3-haiku@20240307",
    "claude-3-sonnet": "claude-3-sonnet@20240229",
    "claude-3-opus": "claude-3-opus@20240229",
    "claude-3-5-haiku": "claude-3-5-haiku@20241022",
    "claude-3-5-sonnet": "claude-3-5-sonnet-v2@20241022",
    "claude-3-7-sonnet": "claude-3-7-sonnet@20250219"
}

class ClaudeVertexEngine:
    """
    A wrapper class for the AnthropicVertex client to make it compatible
    with the existing engine interface.
    """
    def __init__(self, model_name: str, **kwargs):
        try:
            from anthropic import AnthropicVertex
        except ImportError:
            raise ImportError(
                "The 'anthropic' package is required to use Claude models. "
                "Please install it with 'pip install anthropic'."
            )
        
        self.model_name = model_name
        self.vertex_model_name = \
              claude_vertex_model_mapping.get(model_name, model_name)
        # Translate the generic engine options to Messages API parameters:
        # get_engine passes max_tokens_to_sample (legacy Text Completions
        # name) and base_url, which messages.create() rejects.
        kwargs = dict(kwargs)
        kwargs.pop("base_url", None)
        max_tokens = kwargs.pop("max_tokens_to_sample", None) or kwargs.pop("max_tokens", None)
        kwargs["max_tokens"] = int(max_tokens or 4096)
        self.kwargs = kwargs
        
        # GCP project, region and credentials (service-account file or
        # Application Default Credentials, e.g. on Cloud Run)
        settings = load_gcp_settings(region_env="CLAUDE_VERTEX_REGION")
        project_id, region, credentials = \
            settings.project, settings.region, settings.credentials

        # Initialize the AnthropicVertex client
        try:
            self.client = AnthropicVertex(
                project_id=project_id, 
                region=region,
                credentials=credentials
            )
        except Exception as e:
            print(f"Warning: Could not initialize Claude models: {e}")
            print("Please request access to Claude models in your GCP project.")
            print("Falling back to default model...")
            # You could implement a fallback here
            raise ValueError(
                f"Your GCP project ({project_id}) does not"
                f" have access to Claude models. "
            )
    
    def invoke(self, prompt, **kwargs) -> ModelResponse:
        """
        Invoke the Claude model with the given prompt.

        Args:
            prompt: The input prompt as a string
            **kwargs: Additional keyword arguments for the model invocation

        Returns:
            A ModelResponse object with the model's response and token usage
        """
        # Convert string prompt to message format
        messages = [{"role": "user", "content": prompt}]

        # Create the message with the Claude model
        response = self.client.messages.create(
            model=self.vertex_model_name,
            messages=messages,
            **self.kwargs,
            **kwargs
        )

        # Extract content from Claude response
        content = response.content[0].text if response.content else ""

        # Create ModelResponse with content and usage metadata
        model_response = ModelResponse(content)

        # Extract token usage from Claude response
        if hasattr(response, 'usage'):
            model_response.response_metadata = {
                'token_usage': {
                    'prompt_tokens': response.usage.input_tokens,
                    'completion_tokens': response.usage.output_tokens,
                    'total_tokens': response.usage.input_tokens + response.usage.output_tokens
                }
            }

        return model_response