async function loadFeedback() {
  const status = document.getElementById("statusFilter").value;
  const suffix = status ? `?status=${encodeURIComponent(status)}` : "";
  const response = await fetch(`/api/feedback${suffix}`);
  const rows = await response.json();
  document.getElementById("feedbackRows").innerHTML = rows.map(row => `
    <tr>
      <td>${row.id}</td>
      <td>${escapeHtml(row.original_message.slice(0, 100))}</td>
      <td>${row.predicted_label}</td>
      <td>${row.corrected_label}</td>
      <td>${row.status}</td>
      <td>${row.status === "pending"
        ? `<button class="btn btn-sm btn-success" onclick="updateFeedback(${row.id}, 'approve')">Approve</button>
           <button class="btn btn-sm btn-outline-danger" onclick="updateFeedback(${row.id}, 'reject')">Reject</button>`
        : "-"}</td>
    </tr>
  `).join("");
}

async function updateFeedback(id, action) {
  const statusArea = document.getElementById("feedbackStatus");
  statusArea.className = "feedback-status";
  statusArea.textContent = action === "approve"
    ? "Approving correction and retraining the model..."
    : "Rejecting feedback...";
  try {
    const response = await fetch(`/api/feedback/${id}/${action}`, {method: "POST"});
    const data = await response.json();
    if (!response.ok) {
      throw new Error(data.error || "Feedback update failed.");
    }
    statusArea.className = "feedback-status success";
    statusArea.textContent = action === "approve"
      ? `Correction approved. Model updated with ${data.approved_examples} approved example(s).`
      : "Feedback rejected.";
    await loadFeedback();
  } catch (error) {
    statusArea.className = "feedback-status error";
    statusArea.textContent = error.message;
  }
}

function escapeHtml(value) {
  const element = document.createElement("div");
  element.textContent = value;
  return element.innerHTML;
}

document.getElementById("statusFilter").addEventListener("change", loadFeedback);
loadFeedback();
