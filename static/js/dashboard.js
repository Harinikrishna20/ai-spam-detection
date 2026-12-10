async function loadDashboard() {
  const response = await fetch("/api/dashboard");
  const data = await response.json();
  document.getElementById("totalCount").textContent = data.total;
  document.getElementById("spamCount").textContent = data.spam;
  document.getElementById("legitimateCount").textContent = data.legitimate;
  document.getElementById("spamPercentage").textContent = `${data.spam_percentage}%`;
  document.getElementById("recentRows").innerHTML = data.recent.map(row =>
    `<tr><td>${row.id}</td><td>${row.message_type}</td><td>${row.predicted_label}</td><td>${row.confidence}%</td><td>${row.created_at}</td></tr>`
  ).join("");
}
loadDashboard();
