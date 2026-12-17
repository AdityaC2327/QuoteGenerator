from transformers import GPT2LMHeadModel, AutoTokenizer

MODEL_PATH = "gpt2"

def load_generator(model_path=MODEL_PATH):
    """Load a model and tokenizer when generation is requested."""
    model = GPT2LMHeadModel.from_pretrained(model_path)
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    tokenizer.pad_token = tokenizer.eos_token
    return model, tokenizer

def generate_quote(mood, model=None, tokenizer=None):
    if model is None or tokenizer is None:
        model, tokenizer = load_generator()
    input_text = f"Generate a {mood} quote: "
    input_ids = tokenizer.encode(input_text, return_tensors="pt")
    
    # Create attention mask
    attention_mask = input_ids.new_ones(input_ids.shape)
    
    output = model.generate(
        input_ids,
        attention_mask=attention_mask,  # Added attention mask
        max_length=100,
        num_return_sequences=1,
        no_repeat_ngram_size=2,
        temperature=0.7,
        do_sample=True,
        top_k=50,
        top_p=0.95,
        pad_token_id=tokenizer.eos_token_id
    )
    
    # Clean up the generated text
    generated_text = tokenizer.decode(output[0], skip_special_tokens=True)
    # Remove the input prompt from the result
    return generated_text.replace(input_text, "").strip('"')

if __name__ == "__main__":
    mood = input("Enter a mood: ")
    print(f"Generated {mood} quote: \"{generate_quote(mood)}\"")
