An AI Based Translator

This project implements a text translation web application using a **Sequence-to-Sequence (Seq2Seq)** model built with **TensorFlow (Keras)** and served via a **Flask** web interface.  
The model was trained from scratch and deployed for inference through a simple and interactive UI.


Features

- Performs text translation using an **LSTM-based encoder-decoder** model  
- Trained from scratch on a parallel text dataset  
- Uses saved `.h5` model weights for both encoder and decoder  
- Handles input and output tokenization with pre-saved `source_tokenizer.pkl` and `target_tokenizer.pkl` files  
- Flask-based web interface for real-time translation  
- Modular design that can be extended to include attention mechanisms or multilingual support  


