import torch
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

class KannadaToEnglishTranslator:
    def __init__(self, model_name="facebook/nllb-200-distilled-600M", src_lang="kan_Knda", tgt_lang="eng_Latn"):
        """
        Initialize the NLLB translator for Kannada -> English.
        """
        print(f"Loading NLLB model (Kannada -> English): {model_name}...")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(model_name)
        self.src_lang = src_lang
        self.tgt_lang = tgt_lang
        
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model.to(self.device)
        print(f"Model loaded on {self.device}.")

    def translate(self, text):
        """
        Translate text from Kannada to English.
        """
        # Set source language
        self.tokenizer.src_lang = self.src_lang
        
        inputs = self.tokenizer(text, return_tensors="pt", padding=True).to(self.device)
        
        translated_tokens = self.model.generate(
            **inputs, 
            forced_bos_token_id=self.tokenizer.lang_code_to_id[self.tgt_lang], 
            max_length=128
        )
        
        translation = self.tokenizer.batch_decode(translated_tokens, skip_special_tokens=True)[0]
        return translation

if __name__ == "__main__":
    translator = KannadaToEnglishTranslator()
    kannada_text = "ನಮಸ್ಕಾರ, ನನ್ನ ಹೆಸರು ಜಾನ್"
    english_text = translator.translate(kannada_text)
    print(f"Kannada: {kannada_text}")
    print(f"English: {english_text}")
