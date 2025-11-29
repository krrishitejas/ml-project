import json
import os

class KSLGrammarLLM:
    def __init__(self, prompt_file="prompt_templates.json", model_provider="mock", model_name="meta-llama/Meta-Llama-3-8B-Instruct"):
        """
        Initialize the KSL Grammar LLM.
        Args:
            prompt_file (str): Path to the JSON file with prompts.
            model_provider (str): 'mock', 'openai', or 'local' (e.g., Llama 3).
            model_name (str): Name of the model to use if provider is 'local'.
        """
        self.model_provider = model_provider
        self.prompts = self._load_prompts(prompt_file)
        
        if self.model_provider == "local":
            from transformers import pipeline
            print(f"Loading Local LLM: {model_name}...")
            # Use device_map="auto" to use GPU if available
            self.pipe = pipeline("text-generation", model=model_name, device_map="auto", torch_dtype="auto")
            print("Local LLM loaded.")
        
    def _load_prompts(self, filepath):
        try:
            with open(filepath, 'r', encoding='utf-8') as f:
                return json.load(f)
        except FileNotFoundError:
            print(f"Warning: {filepath} not found. Using default prompts.")
            return {"system_prompt": "", "examples": []}

    def _construct_prompt(self, kannada_text):
        system_msg = self.prompts.get("system_prompt", "")
        examples = self.prompts.get("examples", [])
        
        prompt = f"System: {system_msg}\n\n"
        for ex in examples:
            prompt += f"Kannada: {ex['input']}\nKSL Gloss: {ex['output']}\n\n"
        
        prompt += f"Current Task:\nKannada: {kannada_text}\nKSL Gloss:"
        return prompt

    def generate_gloss(self, kannada_text):
        """
        Convert Kannada text to KSL Gloss.
        """
        full_prompt = self._construct_prompt(kannada_text)
        
        if self.model_provider == "mock":
            return self._mock_inference(kannada_text)
        elif self.model_provider == "openai":
            # Placeholder for OpenAI API call
            # return call_openai(full_prompt)
            pass
        elif self.model_provider == "local":
            return self._local_inference(full_prompt)
        
        return "ERROR: Model provider not implemented"

    def _local_inference(self, prompt):
        """
        Run inference using the local Hugging Face pipeline.
        """
        # Adjust generation parameters as needed
        sequences = self.pipe(
            prompt,
            max_new_tokens=50,
            do_sample=True,
            temperature=0.7,
            top_k=50,
            top_p=0.95,
            return_full_text=False
        )
        # Extract the generated text
        generated_text = sequences[0]['generated_text'].strip()
        # Post-processing to get just the gloss if the model chats too much
        # Assuming the model follows the format "KSL Gloss: ..."
        if "KSL Gloss:" in generated_text:
            generated_text = generated_text.split("KSL Gloss:")[-1].strip()
        return generated_text

    def _mock_inference(self, text):
        """
        Simple rule-based mock for testing without an LLM.
        """
        print(f"[Mock LLM] Received prompt:\n{text}\n---")
        # Simple heuristic for demo purposes
        if "ಅಂಗಡಿಗೆ" in text: # store
            return "ME STORE GO"
        if "ಹೆಸರು" in text: # name
            return "NAME YOUR WHAT? (Question Frown)"
        if "ಬಸ್" in text or "Bus" in text: # bus (handling code-switching)
            return "ME FINGERSPELL_BUS WAIT"
        return "ME [UNKNOWN SIGN] GO"

if __name__ == "__main__":
    llm = KSLGrammarLLM(model_provider="mock")
    kannada_input = "ನಾನು ಅಂಗಡಿಗೆ ಹೋಗುತ್ತಿದ್ದೇನೆ"
    gloss = llm.generate_gloss(kannada_input)
    print(f"Input: {kannada_input}")
    print(f"Generated Gloss: {gloss}")
