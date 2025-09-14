# Car Damage Detection with Roboflow Integration

This project implements a car damage detection system that leverages both traditional image processing techniques and advanced AI capabilities through Roboflow integration. The system is designed to identify and assess damage on car images, providing detailed analysis and severity levels.

## Features

- **Hybrid Damage Detection**: Combines a custom-trained model with Roboflow's specialized AI for comprehensive damage analysis.
- **Roboflow Integration**: Seamlessly integrates with the Roboflow API for enhanced damage detection, utilizing a pre-trained model (`car-damages-abjy0/1`).
- **Smart Fallback**: Automatically switches to the custom model if the Roboflow API is unavailable, ensuring continuous operation.
- **Detailed Analysis**: Provides metrics such as damage probability, contrast score, and texture complexity.
- **Roboflow AI Analysis**: Displays specific Roboflow-powered insights including damage count, severity (none, minor, moderate, significant, severe), average confidence, and types of damages detected.
- **Web Application**: A user-friendly web interface for uploading car images and viewing detailed damage reports.

## Project Structure

```
. 
├── jolyn_bolsyn/
│   ├── ml_model/
│   │   ├── enhanced_car_model.py         # Enhanced car model with Roboflow integration
│   │   └── roboflow_damage_detector.py   # Roboflow API integration module
│   ├── web_app/
│   │   ├── app.py                        # Main web application file
│   │   └── templates/
│   │       └── results.html              # Template for displaying damage detection results
│   └── ... (other project files)
└── README.md
```

## Installation and Setup

For detailed instructions on setting up the environment, installing dependencies, and running the application, please refer to the `INSTRUCTIONS.md` file.

## Usage

1. Start the web application as described in `INSTRUCTIONS.md`.
2. Navigate to the application in your web browser (e.g., `http://localhost:8000`).
3. Upload a car image for damage analysis.
4. View the detailed report, which will include both the custom model's analysis and Roboflow's AI-powered damage detection.

## Roboflow API Key

To utilize the Roboflow integration, you will need a Roboflow API key. Please refer to the `INSTRUCTIONS.md` file for guidance on obtaining and configuring your API key.

## Contributing

Contributions are welcome! Please refer to the `CONTRIBUTING.md` (if available) for guidelines.

## License

This project is licensed under the MIT License - see the LICENSE.md file for details.