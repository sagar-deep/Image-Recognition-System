/**
 * main.js
 * Global site behaviors shared across all pages of VisionDetect AI.
 */

document.addEventListener('DOMContentLoaded', () => {
    // Auto-dismiss flash messages after a few seconds
    document.querySelectorAll('.flash').forEach((flash) => {
        setTimeout(() => {
            flash.style.transition = 'opacity 0.4s ease';
            flash.style.opacity = '0';
            setTimeout(() => flash.remove(), 400);
        }, 6000);
    });
});
