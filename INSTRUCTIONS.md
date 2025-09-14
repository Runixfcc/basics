# Installation and Setup Instructions

This document provides detailed instructions for setting up and running the Car Damage Detection application, including how to configure the Roboflow API.

## 1. Clone the Repository

First, clone the project repository to your local machine:

```bash
git clone <repository_url>
cd jolyn_bolsyn
```

## 2. Set up Python Environment

It is recommended to use a virtual environment for this project.

```bash
python -m venv venv
.\venv\Scripts\activate  # On Windows
source venv/bin/activate  # On macOS/Linux
```

## 3. Install Dependencies

Install the required Python packages:

```bash
pip install -r requirements.txt
```

## 4. Roboflow API Key Configuration

To enable the Roboflow AI damage detection, you need to obtain a Roboflow API key and configure it.

1. **Sign up for Roboflow**: If you don't have an account, sign up at [Roboflow](https://app.roboflow.com/).
2. **Get your API Key**: Once logged in, navigate to your workspace settings or project dashboard to find your API key.
3. **Set Environment Variable**: Set your Roboflow API key as an environment variable named `ROBOFLOW_API_KEY`.

   **On Windows (Command Prompt):**
   ```bash
   setx ROBOFLOW_API_KEY "YOUR_ROBOFLOW_API_KEY"
   ```

   **On Windows (PowerShell):**
   ```powershell
   $env:ROBOFLOW_API_KEY="YOUR_ROBOFLOW_API_KEY"
   # For permanent setting, you might need to add this to your PowerShell profile
   ```

   **On macOS/Linux:**
   ```bash
   export ROBOFLOW_API_KEY="YOUR_ROBOFLOW_API_KEY"
   # For permanent setting, add this line to your ~/.bashrc, ~/.zshrc, or ~/.profile file
   ```

   **Note**: Replace `"YOUR_ROBOFLOW_API_KEY"` with your actual Roboflow API key.

## 5. Run the Application

Navigate to the `web_app` directory and run the main application file:

```bash
cd web_app
python app.py
```

## 6. Access the Web Interface

Open your web browser and go to `http://localhost:8000` to access the application.

## 7. Testing with Sample Images

Upload car images through the web interface to test the damage detection functionality. The results page will display analysis from both the custom model and the Roboflow AI.

## Troubleshooting

- If you encounter issues with Roboflow integration, ensure your `ROBOFLOW_API_KEY` environment variable is correctly set and your internet connection is active.
- For Python dependency issues, try reinstalling them: `pip install -r requirements.txt`.
- If the web application does not start, check the terminal for error messages and ensure all previous steps were followed correctly.