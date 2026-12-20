document.addEventListener("DOMContentLoaded", () => {
  const fileInput = document.getElementById("source-file");
  const fileSelection = document.getElementById("file-selection");
  const uploadZone = document.getElementById("upload-zone");
  const error = document.getElementById("request-error");
  const uploadSuccess = document.getElementById("upload-success");
  const deleteDialog = document.getElementById("delete-dialog");
  const deleteFilename = document.getElementById("delete-filename");
  let pendingDelete = null;
  let uploadingFile = null;

  const showFile = () => {
    fileSelection.textContent = fileInput.files.length ? fileInput.files[0].name : "No file selected";
  };
  fileInput.addEventListener("change", () => {
    uploadSuccess.hidden = true;
    showFile();
  });
  ["dragenter", "dragover"].forEach((event) => uploadZone.addEventListener(event, (e) => {
    e.preventDefault();
    uploadZone.classList.add("dragging");
  }));
  ["dragleave", "drop"].forEach((event) => uploadZone.addEventListener(event, (e) => {
    e.preventDefault();
    uploadZone.classList.remove("dragging");
  }));
  uploadZone.addEventListener("drop", (event) => {
    if (event.dataTransfer.files.length > 1) {
      error.textContent = "Please choose one file at a time.";
      error.hidden = false;
    } else if (event.dataTransfer.files.length) {
      fileInput.files = event.dataTransfer.files;
      error.hidden = true;
      uploadSuccess.hidden = true;
      showFile();
    }
  });

  document.body.addEventListener("htmx:confirm", (event) => {
    const button = event.detail.elt.closest("[data-delete-filename]");
    if (!button) return;
    event.preventDefault();
    pendingDelete = event.detail.issueRequest;
    deleteFilename.textContent = button.dataset.deleteFilename;
    deleteDialog.returnValue = "";
    deleteDialog.showModal();
  });
  deleteDialog.querySelector("form").addEventListener("submit", (event) => {
    const issueRequest = pendingDelete;
    pendingDelete = null;
    if (event.submitter.value === "delete" && issueRequest) issueRequest(true);
  });
  deleteDialog.addEventListener("keydown", (event) => {
    if (event.key === "Escape") {
      event.preventDefault();
      pendingDelete = null;
      deleteDialog.close("cancel");
    }
  });

  document.body.addEventListener("htmx:configRequest", (event) => {
    event.detail.headers["X-CSRF-Token"] = document.querySelector('meta[name="csrf-token"]').content;
    if (event.detail.elt.id === "upload-form") {
      uploadingFile = fileInput.files[0];
      uploadSuccess.hidden = true;
    }
    error.hidden = true;
  });
  document.body.addEventListener("htmx:afterRequest", (event) => {
    if (event.detail.elt.id === "upload-form") {
      if (event.detail.successful) {
        if (fileInput.files[0] === uploadingFile) {
          fileInput.value = "";
          showFile();
        }
        uploadSuccess.textContent = `${uploadingFile.name} uploaded and indexed successfully.`;
        uploadSuccess.hidden = false;
      }
      uploadingFile = null;
    }
  });
  document.body.addEventListener("htmx:responseError", (event) => {
    let message = "Something went wrong. Please try again.";
    try {
      const response = JSON.parse(event.detail.xhr.responseText);
      if (typeof response.detail === "string") message = response.detail;
    } catch (e) {
      message = `Request failed (${event.detail.xhr.status}). Please try again.`;
    }
    error.textContent = message;
    error.hidden = false;
    error.scrollIntoView({ behavior: "smooth", block: "nearest" });
  });
  document.body.addEventListener("htmx:sendError", () => {
    error.textContent = "Could not reach the server. Check your connection and try again.";
    error.hidden = false;
  });
  document.body.addEventListener("htmx:afterSwap", (event) => {
    if (event.detail.target.id === "chunks-panel") {
      event.detail.target.scrollIntoView({ behavior: "smooth", block: "start" });
    }
  });
});
