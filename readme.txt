# College FAQ Chatbot

A simple FAQ chatbot that answers common college-related questions using
Natural Language Processing and cosine similarity.

## Features

-   Preprocesses user questions using NLTK
-   Uses TF-IDF for text vectorization
-   Matches questions using cosine similarity
-   Returns the most relevant FAQ answer
-   Handles unknown and empty questions

## Technologies Used

-   Python
-   NLTK
-   Scikit-learn
-   JSON

## Project Files

-   `chatbot.py` - Main chatbot program
-   `faqs.json` - FAQ questions and answers

## Installation

``` bash
pip install nltk scikit-learn
```

## Run

Keep `chatbot.py` and `faqs.json` in the same folder, then run:

``` bash
python chatbot.py
```

Type a college-related question to interact with the chatbot. Type
`exit` to close the program.

## How It Works

The chatbot preprocesses FAQ questions and user input, converts the text
into TF-IDF vectors, and calculates cosine similarity. The answer linked
to the most similar FAQ question is displayed when the similarity score
meets the defined threshold.
