/**
 * upload.js
 * Handles drag-and-drop image upload, live preview, and submit-spinner
 * behavior for the VisionDetect AI homepage.
 */

document.addEventListener('DOMContentLoaded', () => {
    const dropzone = document.getElementById('dropzone');
    const fileInput = document.getElementById('file-input');
    const dropzoneContent = document.getElementById('dropzone-content');
    const previewContent = document.getElementById('preview-content');
    const previewImage = document.getElementById('preview-image');
    const previewFilename = document.getElementById('preview-filename');
    const removeBtn = document.getElementById('remove-preview');
    const submitBtn = document.getElementById('submit-btn');
    const uploadForm = document.getElementById('upload-form');
    const spinnerOverlay = document.getElementById('spinner-overlay');

    if (!dropzone) return; // Not on the upload page

    // Click anywhere in the dropzone (when empty) opens the file picker
    dropzone.addEventListener('click', (e) => {
        if (previewContent.style.display === 'none') {
            fileInput.click();
        }
    });

    // Drag & drop handlers
    ['dragenter', 'dragover'].forEach(evt => {
        dropzone.addEventListener(evt, (e) => {
            e.preventDefault();
            e.stopPropagation();
            dropzone.classList.add('dragover');
        });
    });

    ['dragleave', 'dragend'].forEach(evt => {
        dropzone.addEventListener(evt, (e) => {
            e.preventDefault();
            e.stopPropagation();
            dropzone.classList.remove('dragover');
        });
    });

    dropzone.addEventListener('drop', (e) => {
        e.preventDefault();
        e.stopPropagation();
        dropzone.classList.remove('dragover');
        const files = e.dataTransfer.files;
        if (files.length) {
            fileInput.files = files;
            handleFileSelect(files[0]);
        }
    });

    fileInput.addEventListener('change', () => {
        if (fileInput.files.length) {
            handleFileSelect(fileInput.files[0]);
        }
    });

    function handleFileSelect(file) {
        if (!file.type.startsWith('image/')) {
            alert('Please select a valid image file.');
            return;
        }

        const reader = new FileReader();
        reader.onload = (e) => {
            previewImage.src = e.target.result;
            previewFilename.textContent = `${file.name} (${(file.size / 1024).toFixed(1)} KB)`;
            dropzoneContent.style.display = 'none';
            previewContent.style.display = 'flex';
            submitBtn.disabled = false;
        };
        reader.readAsDataURL(file);
    }

    removeBtn.addEventListener('click', (e) => {
        e.stopPropagation();
        fileInput.value = '';
        previewContent.style.display = 'none';
        dropzoneContent.style.display = 'block';
        submitBtn.disabled = true;
    });

    // Show a loading spinner while YOLO11 inference runs server-side
    uploadForm.addEventListener('submit', () => {
        if (fileInput.files.length === 0) return;
        submitBtn.disabled = true;
        submitBtn.innerHTML = '<span class="btn-icon">⏳</span> Processing...';
        spinnerOverlay.classList.add('active');
    });
});
