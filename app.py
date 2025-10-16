from flask import Flask, render_template, request
import numpy as np
import tensorflow as tf
import pickle
from keras.models import load_model

app = Flask(__name__)

with open('source_tokenizer.pkl', 'rb') as f:
    source_tokenizer = pickle.load(f)
with open('target_tokenizer.pkl', 'rb') as g:
    target_tokenizer = pickle.load(g)
encoder_model_no_attention= load_model('C:/Users/Sushruth/FlaskAPI/encoder_model_no_attention.h5')
decoder_model_no_attention = load_model('C:/Users/Sushruth/FlaskAPI/decoder_model_no_attention.h5')
def translate_without_attention(sentence: str, source_tokenizer, encoder, target_tokenizer, decoder, max_translated_len=30):
    try:
        input_seq = source_tokenizer.texts_to_sequences([sentence])
        tokenized_sentence = source_tokenizer.sequences_to_texts(input_seq)
        print("Tokenized sentence:", tokenized_sentence)

        states = encoder.predict(input_seq)
        print("Initial states shape:", states[0].shape, states[1].shape)

        current_word = '<sos>'
        decoded_sentence = []

        while len(decoded_sentence) < max_translated_len:
            target_seq = np.zeros((1, 1))
            target_seq[0, 0] = target_tokenizer.word_index.get(current_word, 0)  # Consider using a default value

            target_y_proba, h, c = decoder.predict([target_seq] + states)
            target_token_index = np.argmax(target_y_proba[0, -1, :])
            current_word = target_tokenizer.index_word.get(target_token_index, '<unk>')

            if current_word == '<eos>':
                break

            decoded_sentence.append(current_word)
            states = [h, c]

        translated_sentence = ' '.join(decoded_sentence)
        print("Translated sentence:", translated_sentence)
        return tokenized_sentence[0], translated_sentence

    except Exception as e:
        print("Error:", e)
        return None, None
@app.route('/')
def index():
    return render_template('index.html')

@app.route('/translate', methods=['POST'])
def translate():
    try:
        sentence = request.form['sentence']
        tokenized_sentence, translated_sentence = translate_without_attention(
            sentence, source_tokenizer, encoder_model_no_attention,
            target_tokenizer, decoder_model_no_attention
        )
        if tokenized_sentence is None or translated_sentence is None:
            return render_template('index.html', error_message="Translation failed.")
        return render_template('index.html', original_sentence=sentence, translated_sentence=translated_sentence, error_message="")
    except Exception as e:
        return render_template('index.html', error_message=str(e))

if __name__ == '__main__':
    app.run(debug=True)