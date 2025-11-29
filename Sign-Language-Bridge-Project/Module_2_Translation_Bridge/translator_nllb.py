import torch
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

class NLLBTranslator:
    def __init__(self, model_name="facebook/nllb-200-distilled-600M", src_lang="eng_Latn", tgt_lang="kan_Knda"):
        """
        Initialize the NLLB translator.
        Args:
            model_name (str): HuggingFace model name.
            src_lang (str): Source language code (NLLB format).
            tgt_lang (str): Target language code (NLLB format).
        """
        print(f"Loading NLLB model: {model_name}...")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(model_name)
        self.src_lang = src_lang
        self.tgt_lang = tgt_lang
        
        # Move to GPU if available
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model.to(self.device)
        print(f"Model loaded on {self.device}.")

    def translate(self, text):
        """
        Translate text from source language to target language.
        """
        inputs = self.tokenizer(text, return_tensors="pt", padding=True).to(self.device)
        
        # NLLB requires forcing the target language token
        translated_tokens = self.model.generate(
            **inputs, 
            forced_bos_token_id=self.tokenizer.lang_code_to_id[self.tgt_lang], 
            max_length=128
        )
        
        translation = self.tokenizer.batch_decode(translated_tokens, skip_special_tokens=True)[0]
        return translation

if __name__ == "__main__":
    # Test the translator
    translator = NLLBTranslator()
    english_text = "I am going to the store."
    kannada_text = translator.translate(english_text)
    print(f"English: {english_text}")
    print(f"Kannada: {kannada_text}")
