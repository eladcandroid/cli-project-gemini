import google.generativeai as genai
from typing import List, Dict, Any, Optional


class GeminiMessage:
    """Wrapper class to mimic Anthropic's Message structure"""
    def __init__(self, content, role="assistant", stop_reason=None):
        self.content = content if isinstance(content, list) else [TextBlock(content)]
        self.role = role
        self.stop_reason = stop_reason


class TextBlock:
    """Wrapper class to mimic Anthropic's text block structure"""
    def __init__(self, text):
        self.text = text
        self.type = "text"


class ToolUseBlock:
    """Wrapper class to mimic Anthropic's tool use block structure"""
    def __init__(self, id, name, input):
        self.id = id
        self.name = name
        self.input = input
        self.type = "tool_use"


class Gemini:
    def __init__(self, model: str):
        self.model_name = model
        genai.configure()  # API key will be configured from environment
        
        # Configure generation settings
        self.generation_config = genai.GenerationConfig(
            max_output_tokens=8000,
            temperature=1.0,
        )
        
        # Initialize the model
        self.model = genai.GenerativeModel(
            model_name=self.model_name,
            generation_config=self.generation_config
        )

    def add_user_message(self, messages: list, message):
        user_message = {
            "role": "user",
            "content": message.content
            if isinstance(message, GeminiMessage)
            else message,
        }
        messages.append(user_message)

    def add_assistant_message(self, messages: list, message):
        assistant_message = {
            "role": "assistant",
            "content": message.content
            if isinstance(message, GeminiMessage)
            else message,
        }
        messages.append(assistant_message)

    def text_from_message(self, message: GeminiMessage):
        if isinstance(message, GeminiMessage):
            return "\n".join(
                [block.text for block in message.content if hasattr(block, 'type') and block.type == "text"]
            )
        return str(message)

    def _convert_messages_for_gemini(self, messages: List[Dict], system: Optional[str] = None):
        """Convert message format from Anthropic style to Gemini style"""
        gemini_messages = []
        
        # Add system message if present
        if system:
            gemini_messages.append({
                "role": "user",
                "parts": [f"System: {system}"]
            })
            gemini_messages.append({
                "role": "model",
                "parts": ["Understood. I'll follow these instructions."]
            })
        
        # Convert each message
        for msg in messages:
            role = "model" if msg["role"] == "assistant" else msg["role"]
            
            # Handle content that might be a list or string
            content = msg["content"]
            if isinstance(content, list):
                # Extract text from content blocks
                text_parts = []
                for block in content:
                    if isinstance(block, dict) and block.get("type") == "text":
                        text_parts.append(block["text"])
                    elif isinstance(block, dict) and "text" in block:
                        text_parts.append(block["text"])
                    elif hasattr(block, "text"):
                        text_parts.append(block.text)
                    else:
                        text_parts.append(str(block))
                content = "\n".join(text_parts)
            
            gemini_messages.append({
                "role": role,
                "parts": [content]
            })
        
        return gemini_messages

    def _convert_tools_for_gemini(self, tools: List[Dict]) -> List[Dict]:
        """Convert tools from MCP format to Gemini format"""
        gemini_tools = []
        
        for tool in tools:
            # Clean up the input schema by removing title fields
            cleaned_schema = self._clean_schema_for_gemini(tool["input_schema"])
            
            gemini_tool = {
                "function_declarations": [{
                    "name": tool["name"],
                    "description": tool["description"],
                    "parameters": cleaned_schema
                }]
            }
            gemini_tools.append(gemini_tool)
        
        return gemini_tools

    def _clean_schema_for_gemini(self, schema: Dict) -> Dict:
        """Remove title fields from schema recursively"""
        if isinstance(schema, dict):
            cleaned = {}
            for key, value in schema.items():
                if key != "title":  # Skip title fields
                    cleaned[key] = self._clean_schema_for_gemini(value)
            return cleaned
        elif isinstance(schema, list):
            return [self._clean_schema_for_gemini(item) for item in schema]
        else:
            return schema

    def chat(
        self,
        messages,
        system=None,
        temperature=1.0,
        stop_sequences=None,
        tools=None,
        thinking=False,
        thinking_budget=1024,
    ) -> GeminiMessage:
        # Update generation config with temperature
        self.generation_config.temperature = temperature
        
        if stop_sequences:
            self.generation_config.stop_sequences = stop_sequences
        
        # Convert messages to Gemini format
        gemini_messages = self._convert_messages_for_gemini(messages, system)
        
        # Convert tools to Gemini format if provided
        gemini_tools = None
        if tools:
            gemini_tools = self._convert_tools_for_gemini(tools)
        
        # Create model with tools if provided
        model_to_use = self.model
        if gemini_tools:
            model_to_use = genai.GenerativeModel(
                model_name=self.model_name,
                generation_config=self.generation_config,
                tools=gemini_tools
            )
        
        # Create chat session
        chat = model_to_use.start_chat(history=gemini_messages[:-1] if gemini_messages else [])
        
        # Get the last message to send
        if gemini_messages:
            last_message = gemini_messages[-1]["parts"][0]
        else:
            last_message = ""
        
        # Generate response
        response = chat.send_message(last_message)
        
        # Check if response contains function calls
        has_function_calls = False
        content_blocks = []
        
        if response.candidates and response.candidates[0].content.parts:
            for part in response.candidates[0].content.parts:
                if hasattr(part, 'function_call') and part.function_call:
                    has_function_calls = True
                    # Add function call blocks
                    content_blocks.append(ToolUseBlock(
                        id=f"tool_{hash(str(part.function_call))}",
                        name=part.function_call.name,
                        input=dict(part.function_call.args)
                    ))
                elif hasattr(part, 'text') and part.text:
                    # Add text content
                    content_blocks.append(TextBlock(part.text))
            
            if has_function_calls:
                return GeminiMessage(content_blocks, stop_reason="tool_use")
        
        # Wrap response in a GeminiMessage object
        return GeminiMessage(response.text)