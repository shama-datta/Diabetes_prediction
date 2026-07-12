// Shared front-end helpers for the Diabetes Insight Dashboard.
// Page-specific interactivity (chart rendering, form handling) lives in
// inline <script> blocks within each template for clarity and locality.

document.addEventListener("DOMContentLoaded", () => {
  // Auto-dismiss flash messages after a few seconds
  document.querySelectorAll(".flash").forEach((el) => {
    setTimeout(() => {
      el.style.transition = "opacity 0.4s ease";
      el.style.opacity = "0";
      setTimeout(() => el.remove(), 400);
    }, 5000);
  });
});
