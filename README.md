```markdown
# Sonic Sorter: Genre Prediction from Audio DNA

## Overview

Sonic Sorter is a music genre classification project that aims to accurately classify music tracks into their respective genres by analyzing patterns within their audio features using machine learning. By analyzing the "audio DNA" of a song, we can predict its genre with a high degree of accuracy. This project provides a foundation for building applications such as automated music playlist generation, enhanced music discovery, and intelligent music recommendation systems.

## How to Run

To run this project, follow these steps:

1.  **Clone the repository:**
    ```bash
    git clone <repository_url>
    cd <repository_directory>
    ```

2.  **Install the dependencies:**
    ```bash
    pip install -r requirements.txt
    ```

3.  **Run the main script:**
    ```bash
    python main.py
    ```

    **Note:** Ensure you have the necessary audio files in the correct directory and that the `main.py` script is configured to access them.  Refer to the code comments within `main.py` for specific file path configurations and dataset requirements.

## Example Output

After running `main.py`, the script will output the predicted genre for each audio file processed.  The output will typically be in the form of:

```
Filename: song1.mp3, Predicted Genre: Pop
Filename: song2.wav, Predicted Genre: Rock
Filename: song3.ogg, Predicted Genre: Electronic
...
```

The specific output format and the genres predicted will depend on the dataset used and the configuration within the `main.py` script.  The accuracy of the predictions will depend on the model's training and the quality of the input audio features.
```