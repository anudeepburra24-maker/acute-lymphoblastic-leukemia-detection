document.addEventListener("DOMContentLoaded", function () {
  // Mobile sidebar toggle
  const toggleBtn = document.getElementById("sidebarToggle");
  const sidebar = document.getElementById("appSidebar");
  if (toggleBtn && sidebar) {
    toggleBtn.addEventListener("click", function () {
      sidebar.classList.toggle("show");
    });
  }

  // Drag-and-drop image upload & preview
  const dropZone = document.getElementById("dropZone");
  const fileInput = document.getElementById("imageInput");
  const previewContainer = document.getElementById("previewContainer");
  const previewImage = document.getElementById("previewImage");
  const previewName = document.getElementById("previewName");
  const previewMeta = document.getElementById("previewMeta");
  const clearFileBtn = document.getElementById("clearFileBtn");
  const predictBtn = document.getElementById("predictBtn");
  const uploadForm = document.getElementById("uploadForm");
  const uploadError = document.getElementById("uploadError");

  function showError(msg) {
    if (!uploadError) return;
    uploadError.textContent = msg;
    uploadError.classList.remove("d-none");
  }

  function clearError() {
    if (!uploadError) return;
    uploadError.textContent = "";
    uploadError.classList.add("d-none");
  }

  function handleFile(file) {
    clearError();
    if (!file) return;
    const validTypes = ["image/jpeg", "image/png", "image/jpg"];
    const ext = file.name.split(".").pop().toLowerCase();
    if (!validTypes.includes(file.type) && !["jpg", "jpeg", "png"].includes(ext)) {
      showError("Invalid file type. Please upload a JPG, JPEG, or PNG image.");
      fileInput.value = "";
      return;
    }
    if (file.size > 10 * 1024 * 1024) {
      showError("File exceeds the 10 MB maximum upload size.");
      fileInput.value = "";
      return;
    }

    const reader = new FileReader();
    reader.onload = function (e) {
      if (previewImage) previewImage.src = e.target.result;
      if (previewName) previewName.textContent = file.name;
      if (previewMeta) previewMeta.textContent = (file.size / 1024).toFixed(1) + " KB";
      if (previewContainer) previewContainer.classList.remove("d-none");
      if (dropZone) dropZone.classList.add("d-none");
      if (predictBtn) predictBtn.disabled = false;
    };
    reader.readAsDataURL(file);
  }

  if (dropZone && fileInput) {
    dropZone.addEventListener("click", function () {
      fileInput.click();
    });

    ["dragenter", "dragover"].forEach(function (ev) {
      dropZone.addEventListener(ev, function (e) {
        e.preventDefault();
        e.stopPropagation();
        dropZone.classList.add("dragover");
      });
    });

    ["dragleave", "drop"].forEach(function (ev) {
      dropZone.addEventListener(ev, function (e) {
        e.preventDefault();
        e.stopPropagation();
        dropZone.classList.remove("dragover");
      });
    });

    dropZone.addEventListener("drop", function (e) {
      const files = e.dataTransfer.files;
      if (files && files.length > 0) {
        fileInput.files = files;
        handleFile(files[0]);
      }
    });

    fileInput.addEventListener("change", function () {
      if (fileInput.files && fileInput.files.length > 0) {
        handleFile(fileInput.files[0]);
      }
    });
  }

  if (clearFileBtn && fileInput) {
    clearFileBtn.addEventListener("click", function () {
      fileInput.value = "";
      clearError();
      if (previewContainer) previewContainer.classList.add("d-none");
      if (dropZone) dropZone.classList.remove("d-none");
      if (predictBtn) predictBtn.disabled = true;
    });
  }

  if (uploadForm && predictBtn) {
    uploadForm.addEventListener("submit", function () {
      predictBtn.disabled = true;
      predictBtn.innerHTML =
        '<span class="spinner-border spinner-border-sm me-2" role="status"></span>Analyzing Cell Image...';
    });
  }
});
