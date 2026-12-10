const messageText = document.getElementById("messageText");
const messageType = document.getElementById("messageType");
const detectButton = document.getElementById("detectButton");
const clearButton = document.getElementById("clearButton");
const resultArea = document.getElementById("resultArea");
const errorAlert = document.getElementById("errorAlert");

clearButton.addEventListener("click", () => {
  messageText.value = "";
  resultArea.className = "result-empty";
  resultArea.innerHTML = '<div class="radar"><span></span></div><p>Awaiting message</p><small>Results and explanations will appear here</small>';
  errorAlert.classList.add("d-none");
  messageText.focus();
});

detectButton.addEventListener("click", async () => {
  errorAlert.classList.add("d-none");
  detectButton.disabled = true;
  detectButton.innerHTML = "Scanning <b>•••</b>";
  resultArea.className = "result-empty";
  resultArea.innerHTML = '<div class="radar"><span></span></div><p>Analyzing message</p><small>Checking patterns and risk signals</small>';

  try {
    const response = await fetch("/api/predict", {
      method: "POST",
      headers: {"Content-Type": "application/json"},
      body: JSON.stringify({
        message: messageText.value,
        message_type: messageType.value
      })
    });
    const data = await response.json();
    if (!response.ok) {
      throw new Error(data.error || "Prediction failed.");
    }

    const badgeClass = data.label === "spam" ? "result-spam" : "result-legitimate";
    const explanations = data.explanations.map(item => `<li>${escapeHtml(item)}</li>`).join("");
    resultArea.className = "result-loaded";
    resultArea.innerHTML = `
      <span class="result-badge ${badgeClass}">${escapeHtml(data.classification)}</span>
      <p class="mt-3 mb-1"><strong>Confidence:</strong> ${data.confidence}%</p>
      <div class="progress" role="progressbar">
        <div class="progress-bar" style="width:${Math.min(data.confidence, 100)}%"></div>
      </div>
      <h3 class="h6 mt-4">Why this result</h3>
      <ul>${explanations}</ul>
      <div class="mt-3">
        <label class="form-label" for="correctedLabel">Report an incorrect result</label>
        <select id="correctedLabel" class="form-select">
          <option value="">Select corrected class</option>
          <option value="spam">Spam</option>
          <option value="legitimate">Legitimate</option>
        </select>
        <button id="feedbackButton" class="btn btn-outline-danger btn-sm mt-2" type="button">
          Submit feedback
        </button>
      </div>
    `;
    document.getElementById("feedbackButton").addEventListener("click", () =>
      submitFeedback(data)
    );
  } catch (error) {
    resultArea.className = "result-empty";
    resultArea.innerHTML = '<div class="radar"><span></span></div><p>Analysis unavailable</p><small>Check the message and try again</small>';
    errorAlert.textContent = error.message;
    errorAlert.classList.remove("d-none");
  } finally {
    detectButton.disabled = false;
    detectButton.innerHTML = 'Run AI scan <b>↗</b>';
  }
});

function escapeHtml(value) {
  const element = document.createElement("div");
  element.textContent = value;
  return element.innerHTML;
}

async function submitFeedback(data) {
  const correctedLabel = document.getElementById("correctedLabel").value;
  if (!correctedLabel) {
    errorAlert.textContent = "Select the corrected classification.";
    errorAlert.classList.remove("d-none");
    return;
  }
  const response = await fetch("/api/feedback", {
    method: "POST",
    headers: {"Content-Type": "application/json"},
    body: JSON.stringify({
      prediction_id: data.prediction_id,
      message: messageText.value,
      predicted_label: data.label,
      corrected_label: correctedLabel
    })
  });
  const feedbackResult = await response.json();
  if (!response.ok) {
    errorAlert.textContent = feedbackResult.error || "Feedback submission failed.";
    errorAlert.classList.remove("d-none");
    return;
  }
  errorAlert.classList.remove("alert-danger");
  errorAlert.classList.add("alert-success");
  errorAlert.textContent = "Feedback submitted for administrator review.";
  errorAlert.classList.remove("d-none");
}
