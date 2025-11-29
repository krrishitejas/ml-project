import sys
import os

# Increase timeout for Hugging Face downloads to 5 minutes
os.environ["HF_HUB_DOWNLOAD_TIMEOUT"] = "300"

# Add the current directory to sys.path so we can import modules
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

from Module_2_Translation_Bridge.translator_nllb import NLLBTranslator
from Module_2_Translation_Bridge.ksl_grammar_llm import KSLGrammarLLM

def run_bridge_pipeline(english_text, use_mock_llm=True):
    print("--- Starting Linguistic Bridge Pipeline ---")
    print(f"Input English: {english_text}")
    
    # Step 1: English -> Kannada (NLLB)
    # Note: First run might be slow due to model download
    translator = NLLBTranslator() 
    kannada_text = translator.translate(english_text)
    print(f"Step 1 (Translation): {kannada_text}")
    
    # Step 2: Kannada -> KSL Gloss (LLM)
    # Set use_mock_llm=False and configure model_name in KSLGrammarLLM to use real model
    provider = "mock" if use_mock_llm else "local"
    # Example real model: "google/gemma-2b-it" or "meta-llama/Meta-Llama-3-8B-Instruct"
    # Using a smaller model for testing if local:
    model_name = "google/gemma-2b-it" 
    
    llm = KSLGrammarLLM(
        prompt_file=os.path.join(os.path.dirname(__file__), "Module_2_Translation_Bridge/prompt_templates.json"),
        model_provider=provider,
        model_name=model_name
    )
    
    ksl_gloss = llm.generate_gloss(kannada_text)
    print(f"Step 2 (KSL Gloss): {ksl_gloss}")
    print("--- Pipeline Complete ---")
    return ksl_gloss

if __name__ == "__main__":
    # Test Case 1: Simple
    text1 = "I am going to the store."
    run_bridge_pipeline(text1, use_mock_llm=True)
    
    print("\n" + "="*30 + "\n")
    
    # Test Case 2: Code Switching (Bus)
    text2 = "I am waiting for the bus."
    run_bridge_pipeline(text2, use_mock_llm=True)
