async function loadComparison() {
  const response = await fetch("/api/model-comparison");
  const rows = await response.json();
  document.getElementById("comparisonRows").innerHTML = rows.map(row =>
    `<tr><td>${row.model}</td><td>${Number(row.accuracy).toFixed(4)}</td><td>${Number(row.precision).toFixed(4)}</td><td>${Number(row.recall).toFixed(4)}</td><td>${Number(row.f1).toFixed(4)}</td></tr>`
  ).join("");
}
loadComparison();
