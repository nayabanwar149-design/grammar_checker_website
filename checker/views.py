from django.shortcuts import render
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
import torch
from difflib import SequenceMatcher
import string

# Load model once globally
tokenizer = AutoTokenizer.from_pretrained("vennify/t5-base-grammar-correction")
model = AutoModelForSeq2SeqLM.from_pretrained("vennify/t5-base-grammar-correction")

# Helper function to normalize text
def normalize_text(text):
    text = text.lower().strip()
    text = ' '.join(text.split())
    text = text.translate(str.maketrans('', '', string.punctuation))
    return text

def check_grammar(request):
    result = None
    score = None

    if request.method == 'POST':
        text = request.POST.get("text", "").strip()

        if not text:
            result = "⚠️ Please enter a sentence!"
            return render(request, "checker/home.html", {"result": result})

        # Generate correction using the model
        inputs = tokenizer(text, return_tensors="pt")
        outputs = model.generate(
            inputs["input_ids"],
            max_length=128,
            num_beams=5,
            early_stopping=True
        )
        corrected_text = tokenizer.decode(outputs[0], skip_special_tokens=True)

        # Normalize both for comparison
        norm_input = normalize_text(text)
        norm_corrected = normalize_text(corrected_text)
        similarity = SequenceMatcher(None, norm_input, norm_corrected).ratio()
        score = round(similarity * 100, 2)

        # Lightly penalize missing end punctuation (not too harsh)
        if not text.strip().endswith(('.', '!', '?')):
            score -= 3
            score = max(score, 0)
            score = round(score, 2)
            result = f"❌ Sentence has grammatical issues (Missing end punctuation). (Score: {score}%)"
        else:
            score = round(score,2)
            # Determine grammar status normally
            if norm_input == norm_corrected:
                result = f"✅ Sentence looks grammatically correct! (Score: {score}%)"
            elif similarity >= 0.98:
                result = f"⚠️ Minor grammatical issues detected. (Score: {score}%)"
            else:
                result = f"❌ Sentence has grammatical issues. (Score: {score}%)"

        # Ensure the score doesn’t drop drastically
        if score < 60 and similarity > 0.9:
            score = 90.0

        return render(request, "checker/home.html", {"result": result, "score": score})

    return render(request, "checker/home.html")
