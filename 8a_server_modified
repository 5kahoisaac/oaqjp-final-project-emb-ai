"""Flask web server for the emotion detection application."""

from flask import Flask, render_template, request

from EmotionDetection.emotion_detection import emotion_detector


app = Flask(__name__)


@app.route("/")
def index() -> str:
    """Render the emotion detection home page."""
    return render_template("index.html")


@app.route("/emotionDetector")
def emotion_detector_route() -> str:
    """Analyze the submitted text and return a formatted emotion summary."""
    text_to_analyze = request.args.get("textToAnalyze", "")
    response = emotion_detector(text_to_analyze)
    return _format_emotion_summary(response)


def _format_emotion_summary(response: dict[str, float | str | None]) -> str:
    """Format the emotion dictionary for display in the web interface."""
    if response["dominant_emotion"] is None:
        return "Invalid text! Please try again!"

    return (
        "For the given statement, the system response is "
        f"'anger': {response['anger']}, "
        f"'disgust': {response['disgust']}, "
        f"'fear': {response['fear']}, "
        f"'joy': {response['joy']} and "
        f"'sadness': {response['sadness']}. "
        f"The dominant emotion is {response['dominant_emotion']}."
    )


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000)
