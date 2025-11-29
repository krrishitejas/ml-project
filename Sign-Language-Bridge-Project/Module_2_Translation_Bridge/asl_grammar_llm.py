import json
import os

class ASLGrammarLLM:
    def __init__(self, prompt_file="prompt_templates_asl.json", model_provider="mock"):
        """
        Initialize the ASL Grammar LLM (English Text -> ASL Gloss).
        """
        self.model_provider = model_provider
        self.prompts = self._load_prompts(prompt_file)
        
    def _load_prompts(self, filepath):
        try:
            with open(filepath, 'r', encoding='utf-8') as f:
                return json.load(f)
        except FileNotFoundError:
            return {"system_prompt": "", "examples": []}

    def generate_gloss(self, english_text):
        """
        Convert English text to ASL Gloss.
        """
        if self.model_provider == "mock":
            return self._mock_inference(english_text)
        # Add real LLM logic here if needed
        return "ERROR"

    def _mock_inference(self, text):
        print(f"[Mock ASL LLM] Input: {text}")
        if "hello" in text.lower():
            return "HELLO"
        if "name" in text.lower():
            return "MY NAME JOHN"
        return "I UNDERSTAND"

if __name__ == "__main__":
    llm = ASLGrammarLLM()
    print(llm.generate_gloss("Hello, my name is John"))
