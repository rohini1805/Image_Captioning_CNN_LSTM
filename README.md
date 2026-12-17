# Image Captioning Using CNN and LSTM

## Project Overview

Image Captioning is a Deep Learning application that automatically generates meaningful natural-language descriptions for images.

This project uses a **CNN (ResNet50) as an Encoder** to extract visual features from an image and an **LSTM as a Decoder** to generate captions based on those features.

The application allows users to upload an image and view its generated caption through a Streamlit web interface.

## Project Objective

The main objective of this project is to develop an AI-based image captioning system that can understand the contents of an image and describe it using natural language.

## Technologies Used

- Python
- TensorFlow / Keras
- CNN (ResNet50)
- LSTM (Long Short-Term Memory)
- NumPy
- Pandas
- Matplotlib
- PIL (Pillow)
- Streamlit

## Model Architecture

This project follows an Encoder-Decoder architecture.

### 1. CNN Encoder – ResNet50

- Uses the pretrained ResNet50 architecture.
- Extracts important visual features from input images.
- Converts images into feature representations.
- The classification output layer is not used for caption generation.

### 2. LSTM Decoder

- Receives the extracted image features.
- Uses previously generated words to predict the next word.
- Generates captions one word at a time.
- Stops generating when the end-of-sequence token is reached.

## Project Workflow

1. Load the image dataset and caption file.
2. Preprocess images and text captions.
3. Extract image features using ResNet50.
4. Tokenize captions and prepare sequences.
5. Train the LSTM decoder using image features and caption sequences.
6. Generate captions for new images.
7. Display predictions through a Streamlit application.

## Dataset

**Dataset:** Flickr8k

The Flickr8k dataset contains images with multiple human-written captions.

Dataset link: https://www.kaggle.com/datasets/adityajn105/flickr8k

Download the dataset separately and place the image and caption files in the appropriate project data folders.

## Project Structure

```text
Image_Captioning_CNN_LSTM/
│
├── data/
│   ├── images/
│   └── captions.txt
│
├── models/
│   ├── caption_model.keras
│   └── tokenizer.pkl
│
├── app.py
├── train.py
├── predict.py
├── evaluate.py
├── requirements.txt
├── README.md
└── .gitignore
```

*Note: The structure above is illustrative. Adjust the filenames and folders to match the actual files in your project.*

## Installation and Setup

### Step 1: Clone the Repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

### Step 2: Navigate to the Project Folder

```bash
cd Image_Captioning_CNN_LSTM
```

### Step 3: Create a Virtual Environment (Optional)

```bash
python -m venv .venv
```

Activate it on Windows:

```bash
.venv\Scripts\activate
```

### Step 4: Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 5: Run the Application

```bash
python -m streamlit run app.py
```

Open the local URL displayed in the terminal.

## Application Features

- Upload an image through the web interface.
- Extract visual features using ResNet50.
- Generate a natural-language caption using LSTM.
- Display the generated caption.
- Simple and interactive Streamlit interface.

## Sample Output

Upload screenshots of your actual application and generated captions in this section.

Example:

- Input: An image containing a person playing with a dog.
- Output: A generated caption describing the person and the dog.

*The example above is illustrative, not a measured prediction from the model.*

## Learning Outcomes

Through this project, I learned:

- Fundamentals of Computer Vision.
- CNN-based image feature extraction.
- ResNet50 transfer learning.
- LSTM architecture and sequence generation.
- Encoder-Decoder architecture.
- Text preprocessing and tokenization.
- Building an end-to-end Deep Learning application.
- Creating a user interface using Streamlit.

## Future Improvements

- Improve caption quality and accuracy.
- Experiment with attention mechanisms.
- Explore Vision Transformers and Transformer decoders.
- Improve the application interface.

## Author

**Name:** Rohini Barre

**GitHub:** https://github.com/rohini1805/Image_Captioning_CNN_LSTM

---

⭐ If you find this project useful, feel free to explore the repository and share your feedback.
