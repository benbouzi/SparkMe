
import os

from src.utils.llm.models.gcp import load_gcp_settings

from src.utils.llm.models.data import ModelResponse



# List of supported Gemini models
gemini_models = [
    "gemini-1.5-pro-001",
    "gemini-1.5-pro-002",
    "gemini-1.5-flash",
    "gemini-2.0-flash"
]

class GeminiVertexEngine:
    """
    A wrapper class for the Gemini models on Vertex AI to make it compatible
    with the existing engine interface.
    """
    def __init__(self, model_name: str, **kwargs):
        try:
            from vertexai import generative_models
            from vertexai.generative_models import GenerativeModel, GenerationConfig
            from vertexai import init
        except ImportError:
            raise ImportError(
                "Please install it with 'pip install google-cloud-aiplatform'."
            )
        
        self.model_name = model_name
        self.kwargs = kwargs
        self.GenerationConfig = GenerationConfig
        
        # GCP project, region and credentials (service-account file or
        # Application Default Credentials, e.g. on Cloud Run)
        settings = load_gcp_settings()
        project_id, region, credentials = \
            settings.project, settings.region, settings.credentials

        # Initialize Vertex AI with the credentials
        try:
            init(
                project=project_id,
                location=region,
                credentials=credentials
            )
            
            # Store the GenerativeModel class for later use
            self.GenerativeModel = GenerativeModel
            
        except Exception as e:
            print(f"Warning: Could not initialize Gemini models: {e}")
            print("Falling back to default model...")
            raise ValueError(
                f"Your GCP project ({project_id}) does not "
                f"have access to Gemini models."
            )
    
    def invoke(self, prompt, **kwargs) -> ModelResponse:
        """
        Invoke the Gemini model with the given prompt.

        Args:
            prompt: The input prompt as a string
            **kwargs: Additional keyword arguments for the model invocation

        Returns:
            A ModelResponse object with the model's response and token usage
        """
        # Initialize the model
        model = self.GenerativeModel(model_name=self.model_name)

        # Merge kwargs from init with kwargs from invoke
        # with the invoke kwargs taking precedence
        config_params = {**self.kwargs, **kwargs}

        # Extract generation config parameters
        generation_params = {}

        # Map specific parameters that need special handling
        if "max_output_tokens" in config_params:
            generation_params["max_output_tokens"] = config_params.pop("max_output_tokens")

        # Add other supported generation parameters
        for param in [
            "temperature", "top_p", "top_k", "candidate_count",
            "presence_penalty", "frequency_penalty", "stop_sequences",
            "seed"
        ]:
            # Convert snake_case to camelCase for some parameters
            api_param = param
            if param == "top_p":
                api_param = "topP"
            elif param == "top_k":
                api_param = "topK"

            if api_param in config_params:
                generation_params[api_param] = config_params.pop(api_param)

        # Create generation config
        generation_config = None
        if generation_params:
            generation_config = self.GenerationConfig(**generation_params)

        # Generate content
        response = model.generate_content(
            prompt,
            generation_config=generation_config
        )

        # Create ModelResponse with content and usage metadata
        model_response = ModelResponse(response.text)

        # Extract token usage from Gemini response
        if hasattr(response, 'usage_metadata'):
            usage = response.usage_metadata
            model_response.response_metadata = {
                'token_usage': {
                    'prompt_tokens': usage.prompt_token_count,
                    'completion_tokens': usage.candidates_token_count,
                    'total_tokens': usage.total_token_count
                }
            }

        return model_response 