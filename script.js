// Same-origin in production; falls back to localhost if the HTML is opened as a file.
const API_URL = window.location.protocol === "file:"
    ? "http://127.0.0.1:8000/predict"
    : "/predict";

const form = document.getElementById("predictForm");
const predictBtn = document.getElementById("predictBtn");
const panel = document.getElementById("resultPanel");
const ringBar = document.getElementById("ringBar");
const scoreValue = document.getElementById("scoreValue");
const bandTitle = document.getElementById("bandTitle");
const bandText = document.getElementById("bandText");
const errorText = document.getElementById("errorText");

const RING_LENGTH = 326.73; // circumference of the ring (2 * pi * 52)
const TEXT_FIELDS = ["Gender", "Education_Level"];

// Score ranges are illustrative, used only to describe the number.
const BANDS = {
    low:  { title: "Lower range",  text: "In the training data, more sleep and less social media time are linked with higher scores." },
    mid:  { title: "Middle range", text: "This estimate sits in the middle of the scale." },
    high: { title: "Higher range", text: "This estimate sits in the higher part of the scale." }
};

function resetResult() {
    panel.dataset.state = "empty";
    scoreValue.textContent = "–";
    ringBar.style.strokeDashoffset = RING_LENGTH;
}

function showScore(score) {
    const clamped = Math.max(0, Math.min(100, score));
    const key = clamped < 50 ? "low" : clamped < 70 ? "mid" : "high";

    bandTitle.textContent = BANDS[key].title;
    bandText.textContent = BANDS[key].text;
    scoreValue.textContent = clamped.toFixed(1);
    panel.dataset.state = key;
    ringBar.style.strokeDashoffset = RING_LENGTH * (1 - clamped / 100);
}

function showError(message) {
    scoreValue.textContent = "–";
    ringBar.style.strokeDashoffset = RING_LENGTH;
    errorText.textContent = message;
    panel.dataset.state = "error";
}

// Clear the old result as soon as the user changes anything
form.addEventListener("input", function () {
    if (panel.dataset.state !== "empty" && panel.dataset.state !== "loading") {
        resetResult();
    }
});

form.addEventListener("reset", resetResult);

form.addEventListener("submit", async function (event) {
    event.preventDefault(); // the browser already checked required fields and min/max

    // Collect the form data; numbers become real numbers
    const studentData = {};
    new FormData(form).forEach(function (value, key) {
        studentData[key] = TEXT_FIELDS.includes(key) ? value : Number(value);
    });

    // Loading state (also removes the previous result)
    resetResult();
    panel.dataset.state = "loading";
    predictBtn.disabled = true;
    predictBtn.textContent = "Predicting…";

    try {
        const response = await fetch(API_URL, {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify(studentData)
        });

        const result = await response.json();

        if (!response.ok) {
            throw new Error("Some values are outside the allowed range. Check the fields and try again.");
        }

        showScore(Number(result.predicted_mental_health_score));

    } catch (error) {
        const offline = error instanceof TypeError; // fetch could not reach the server
        showError(
            offline
                ? "Can't reach the backend. Start it with: python -m uvicorn app:app --reload"
                : error.message
        );
        console.error("Prediction error:", error);

    } finally {
        predictBtn.disabled = false;
        predictBtn.textContent = "Predict mental health score";
    }
});