(function () {
  "use strict";

  const API_URL = window.location.protocol === "file:" ? "http://127.0.0.1:8000" : "http://127.0.0.1:8000";
  const WS_URL = "ws://127.0.0.1:8000/recognize/webcam";

  let imageFile = null;
  let videoFile = null;
  let uploadEnrollFiles = [];
  let enrollmentMethod = "upload";
  let enrollmentCameraStream = null;
  let enrollmentAngleIndex = 0;
  let enrollmentAngleFiles = [null, null, null, null, null];
  let cameraStream = null;
  let socket = null;
  let cameraTimer = null;

  const $ = window.jQuery;

  function toast(message, type) {
    type = type || "info";
    const colors = { success: "text-bg-success", danger: "text-bg-danger", warning: "text-bg-warning", info: "text-bg-primary" };
    const html = `<div class="toast ${colors[type] || colors.info}" role="alert"><div class="d-flex"><div class="toast-body">${$("<div>").text(message).html()}</div><button type="button" class="btn-close btn-close-white me-2 m-auto" data-bs-dismiss="toast"></button></div></div>`;
    const $toast = $(html);
    $("#toastContainer").append($toast);
    new bootstrap.Toast($toast[0], { delay: 4000 }).show();
  }

  function showAlert(message, type) {
    type = type || "info";
    const $alert = $("#globalAlert");
    $alert.removeClass("d-none alert-success alert-danger alert-warning alert-info").addClass("alert-" + type).text(message);
    setTimeout(() => $alert.addClass("d-none"), 5000);
  }

  async function apiRequest(path, options) {
    const response = await fetch(API_URL + path, options);
    let data = null;
    try { data = await response.json(); } catch (_) {}
    if (!response.ok) {
      const detail = data && data.detail ? data.detail : "Request failed.";
      throw new Error(detail);
    }
    return data;
  }

  function setBackendStatus(online) {
    $("#backendStatusDot, #sidebarStatusDot").removeClass("online offline").addClass(online ? "online" : "offline");
    $("#backendStatusText").text(online ? "Connected" : "Offline");
    $("#sidebarStatusText").text(online ? "Connected" : "Offline");
  }

  function setRecognitionThreshold(data) {
    const threshold = data && data.model_loaded && data.recognition_threshold;
    if (typeof threshold === "number" && Number.isFinite(threshold)) {
      $("#recognitionThresholdValue").text(String(threshold));
    } else {
      $("#recognitionThresholdValue").text("Unavailable");
    }
  }

  async function checkBackend() {
    try {
      const data = await apiRequest("/health");
      setRecognitionThreshold(data);
      setBackendStatus(Boolean(data.status === "ok" && data.model_loaded));
    } catch (_) {
      $("#recognitionThresholdValue").text("Error loading threshold");
      setBackendStatus(false);
    }
  }

  function navigate(section) {
    $(".app-section").removeClass("active");
    $("#" + section).addClass("active");
    $(".side-nav .nav-link").removeClass("active");
    $('.side-nav .nav-link[data-section="' + section + '"]').addClass("active");
    const title = {
      dashboard: "Dashboard", image: "Image Recognition", webcam: "Webcam Recognition",
      video: "Video Recognition", enroll: "Face Enrollment", gallery: "Face Gallery"
    }[section];
    $("#pageTitle").text(title || "Dashboard");
    $(".sidebar").removeClass("open");
    if (section !== "webcam" && cameraStream) stopCamera();
    if (section !== "enroll" && enrollmentCameraStream) stopEnrollmentCamera();
    if (section === "gallery") loadGallery();
  }

  $(document).on("click", "[data-section]", function (event) {
    event.preventDefault();
    navigate($(this).attr("data-section"));
  });
  $("#mobileMenu").on("click", () => $(".sidebar").toggleClass("open"));

  function setButtonLoading($button, loading, text) {
    if (loading) {
      $button.data("original-html", $button.html());
      $button.prop("disabled", true).html('<span class="spinner-border spinner-border-sm"></span> ' + text);
    } else {
      $button.prop("disabled", false).html($button.data("original-html") || text);
    }
  }

  function escapeHtml(value) {
    return $("<div>").text(value == null ? "" : String(value)).html();
  }

  function distanceText(distance) {
    return distance == null ? "N/A" : Number(distance).toFixed(6);
  }

  function confidenceLabel(face) {
    if (face.status === "Recognized") return "Match confidence";
    return "Unknown distance score";
  }

  function renderConfidence(face) {
    const recognized = face.status === "Recognized";
    const confidence = Number(face.confidence || 0);
    const identity = face.identity || "Unknown";
    return `
      <div class="result-card">
        <div class="result-card-header">
          <div><strong>${escapeHtml(identity)}</strong><div class="text-muted small">Distance: ${distanceText(face.distance)}</div></div>
          <span class="status-pill ${recognized ? "recognized" : "unknown"}">${recognized ? "Known" : "Unknown"}</span>
        </div>
        <div class="match-meter">
          <div class="meter-label"><span>${confidenceLabel(face)}</span><strong>${confidence.toFixed(1)}%</strong></div>
          <div class="meter-track"><div class="meter-fill ${recognized ? "" : "unknown"}" style="width:${Math.max(0, Math.min(100, confidence))}%"></div></div>
        </div>
        ${recognized ? "" : `<div class="unknown-alert"><i class="bi bi-exclamation-triangle-fill"></i> Unknown Person Alert: no enrolled identity matched the threshold.</div>`}
        <div class="score-note">Distance-derived match score, not a calibrated probability.</div>
      </div>`;
  }

  function drawImageWithBoxes(canvas, file, boxes) {
    const context = canvas.getContext("2d");
    const image = new Image();
    image.onload = function () {
      canvas.width = image.naturalWidth;
      canvas.height = image.naturalHeight;
      context.drawImage(image, 0, 0);
      boxes.forEach((face) => {
        const box = face.box;
        context.strokeStyle = face.status === "Recognized" ? "#13a67a" : "#dc3545";
        context.fillStyle = context.strokeStyle;
        context.lineWidth = Math.max(2, canvas.width / 250);
        context.strokeRect(box.x, box.y, box.width, box.height);
        const label = `${face.identity || "Unknown"} ${Number(face.confidence || 0).toFixed(1)}%`;
        context.font = `${Math.max(14, canvas.width / 35)}px Arial`;
        const textWidth = context.measureText(label).width + 14;
        context.fillRect(box.x, Math.max(0, box.y - 28), textWidth, 28);
        context.fillStyle = "#ffffff";
        context.fillText(label, box.x + 7, Math.max(18, box.y - 8));
      });
    };
    image.src = URL.createObjectURL(file);
  }

  $("#imageInput").on("change", function () {
    imageFile = this.files[0] || null;
    if (!imageFile) return;
    $("#imagePreviewWrap").removeClass("d-none");
    drawImageWithBoxes(document.getElementById("imageOverlay"), imageFile, []);
    $("#recognizeImageButton").prop("disabled", false);
  });

  $("#recognizeImageButton").on("click", async function () {
    if (!imageFile) return;
    const formData = new FormData();
    formData.append("file", imageFile);
    const $button = $(this);
    setButtonLoading($button, true, "Recognizing...");
    $("#imageResults").html('<div class="empty-result"><div class="spinner-border text-primary"></div><p>Analyzing face...</p></div>');
    try {
      const data = await apiRequest("/recognize/image", { method: "POST", body: formData });
      const boxes = data.faces || [];
      drawImageWithBoxes(document.getElementById("imageOverlay"), imageFile, boxes);
      if (!boxes.length) {
        $("#imageResults").html('<div class="empty-result"><i class="bi bi-person-x"></i><p>No face was detected in this image.</p></div>');
      } else {
        $("#imageResults").html(
          `<div class="metric-row mb-2"><div class="metric-box"><small>Detected faces</small><strong>${data.detected_face_count}</strong></div><div class="metric-box"><small>Latency</small><strong>${data.processing_latency_ms} ms</strong></div></div>` +
          boxes.map(renderConfidence).join("")
        );
      }
    } catch (error) {
      showAlert(error.message, "danger");
      $("#imageResults").html(`<div class="unknown-alert">${escapeHtml(error.message)}</div>`);
    } finally {
      setButtonLoading($button, false, "Recognize Image");
    }
  });

  function clearWebcamOverlay() {
    const canvas = document.getElementById("webcamOverlay");
    canvas.width = 0;
    canvas.height = 0;
  }

  function drawWebcamOverlay(result) {
    const video = document.getElementById("webcamVideo");
    const canvas = document.getElementById("webcamOverlay");
    if (!video.videoWidth || !video.videoHeight) return;
    canvas.width = video.videoWidth;
    canvas.height = video.videoHeight;
    const context = canvas.getContext("2d");
    context.clearRect(0, 0, canvas.width, canvas.height);
    (result.faces || []).forEach((face) => {
      const box = face.box;
      context.strokeStyle = face.status === "Recognized" ? "#13a67a" : "#dc3545";
      context.fillStyle = context.strokeStyle;
      context.lineWidth = 3;
      context.strokeRect(box.x, box.y, box.width, box.height);
      context.font = "16px Arial";
      const label = `${face.identity || "Unknown"} ${Number(face.confidence || 0).toFixed(1)}%`;
      context.fillRect(box.x, Math.max(0, box.y - 26), context.measureText(label).width + 12, 26);
      context.fillStyle = "#fff";
      context.fillText(label, box.x + 6, Math.max(17, box.y - 7));
    });
  }

  async function startCamera() {
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      showAlert("Camera access is not supported in this browser.", "danger");
      return;
    }
    try {
      cameraStream = await navigator.mediaDevices.getUserMedia({
        video: { facingMode: "user", width: { ideal: 640 }, height: { ideal: 480 } },
        audio: false
      });
      const video = document.getElementById("webcamVideo");
      video.srcObject = cameraStream;
      await video.play();
      $("#cameraPlaceholder").hide();
      $("#startCamera").prop("disabled", true);
      $("#stopCamera").prop("disabled", false);
      $(".live-indicator").addClass("active");
      openWebcamSocket();
    } catch (error) {
      showAlert(error.name === "NotAllowedError" ? "Camera permission was denied." : "Could not start the camera.", "danger");
    }
  }

  function openWebcamSocket() {
    if (socket) socket.close();
    const frameSkip = $("#frameSkip").val();
    socket = new WebSocket(`${WS_URL}?frame_skip=${encodeURIComponent(frameSkip)}`);
    socket.binaryType = "arraybuffer";

    socket.onopen = () => {
      toast("Webcam connection established.", "success");
      captureFrames();
    };
    socket.onmessage = (event) => {
      const data = JSON.parse(event.data);
      if (data.error) {
        $("#webcamResults").html(`<div class="unknown-alert">${escapeHtml(data.error)}</div>`);
        return;
      }
      $("#webcamFps").text(Number(data.fps || 0).toFixed(1));
      $("#webcamLatency").text(`${Number(data.frame_processing_latency_ms || data.processing_latency_ms || 0).toFixed(1)} ms`);
      drawWebcamOverlay(data);
      $("#webcamResults").html(
        `<div class="metric-row mb-2"><div class="metric-box"><small>Processed frames</small><strong>${data.processed_frames || 0}</strong></div><div class="metric-box"><small>Skipped frames</small><strong>${data.skipped_frames || 0}</strong></div></div>` +
        (data.faces || []).map(renderConfidence).join("") +
        (!(data.faces || []).length ? '<div class="empty-result"><p>No face detected in this frame.</p></div>' : "")
      );
    };
    socket.onerror = () => showAlert("The webcam WebSocket connection failed.", "danger");
    socket.onclose = () => {
      if (cameraStream) $("#webcamResults").html('<div class="empty-result"><p>Webcam connection closed.</p></div>');
    };
  }

  function captureFrames() {
    if (cameraTimer) clearInterval(cameraTimer);
    const video = document.getElementById("webcamVideo");
    const canvas = document.getElementById("captureCanvas");
    const context = canvas.getContext("2d");
    cameraTimer = setInterval(() => {
      if (!cameraStream || !socket || socket.readyState !== WebSocket.OPEN || video.readyState < 2) return;
      canvas.width = 640;
      canvas.height = Math.round(canvas.width * video.videoHeight / video.videoWidth);
      context.drawImage(video, 0, 0, canvas.width, canvas.height);
      canvas.toBlob((blob) => {
        if (blob && socket && socket.readyState === WebSocket.OPEN) socket.send(blob);
      }, "image/jpeg", 0.75);
    }, 250);
  }

  function stopCamera() {
    if (cameraTimer) clearInterval(cameraTimer);
    cameraTimer = null;
    if (socket) {
      socket.close();
      socket = null;
    }
    if (cameraStream) {
      cameraStream.getTracks().forEach((track) => track.stop());
      cameraStream = null;
    }
    const video = document.getElementById("webcamVideo");
    video.srcObject = null;
    $("#cameraPlaceholder").show();
    $("#startCamera").prop("disabled", false);
    $("#stopCamera").prop("disabled", true);
    $(".live-indicator").removeClass("active");
    $("#webcamFps").text("0");
    $("#webcamLatency").text("0 ms");
    clearWebcamOverlay();
  }

  $("#startCamera").on("click", startCamera);
  $("#stopCamera").on("click", stopCamera);
  $("#frameSkip").on("change", () => {
    if (cameraStream) openWebcamSocket();
  });

  $("#videoInput").on("change", function () {
    videoFile = this.files[0] || null;
    if (!videoFile) return;
    const url = URL.createObjectURL(videoFile);
    const preview = document.getElementById("videoPreview");
    preview.src = url;
    preview.classList.remove("d-none");
    $("#processVideoButton").prop("disabled", false);
  });

  $("#processVideoButton").on("click", async function () {
    if (!videoFile) return;
    const formData = new FormData();
    formData.append("file", videoFile);
    formData.append("frame_skip", $("#videoFrameSkip").val());
    const $button = $(this);
    setButtonLoading($button, true, "Processing...");
    $("#videoResults").html('<div class="empty-result"><div class="spinner-border text-primary"></div><p>Processing video frames...</p></div>');
    try {
      const data = await apiRequest("/recognize/video", { method: "POST", body: formData });
      $("#videoResults").html(`
        <div class="metric-row">
          <div class="metric-box"><small>Processed frames</small><strong>${data.processed_frames}</strong></div>
          <div class="metric-box"><small>Skipped frames</small><strong>${data.skipped_frames}</strong></div>
          <div class="metric-box"><small>FPS</small><strong>${data.fps}</strong></div>
          <div class="metric-box"><small>Latency</small><strong>${data.average_recognition_latency_ms} ms</strong></div>
        </div>
        <div class="metric-box mt-2"><small>Average frame processing</small><strong>${data.average_frame_processing_ms || 0} ms</strong></div>
        <div class="result-card mt-3"><strong>Recognized identities</strong><p class="mt-2 mb-0">${(data.recognized_identity_names || []).length ? escapeHtml(data.recognized_identity_names.join(", ")) : "No identity matched."}</p></div>
        <div class="score-note">Processed output: ${escapeHtml(data.processed_video || "Not returned")}</div>`);
      if (data.processed_video) {
        const processedName = data.processed_video.split(/[\\\\/]/).pop();
        const processedUrl = API_URL + "/processed-video/" + encodeURIComponent(processedName);
        const processedVideo = document.getElementById("processedVideoPreview");
        const processedVideoError = document.getElementById("processedVideoError");
        processedVideoError.classList.add("d-none");
        processedVideo.onerror = function () {
          processedVideoError.textContent =
            "The browser could not play the processed video. A compatible H.264 or browser-safe encoder is required.";
          processedVideoError.classList.remove("d-none");
        };
        processedVideo.src = processedUrl;
        processedVideo.classList.remove("d-none");
        processedVideo.load();
      }
    } catch (error) {
      showAlert(error.message, "danger");
      $("#videoResults").html(`<div class="unknown-alert">${escapeHtml(error.message)}</div>`);
    } finally {
      setButtonLoading($button, false, "Process Video");
    }
  });

  $(".enrollment-tab").on("click", function () {
    enrollmentMethod = $(this).attr("data-enroll-method");
    $(".enrollment-tab").removeClass("active");
    $(this).addClass("active");
    $(".enrollment-method").removeClass("active");
    $(enrollmentMethod === "upload" ? "#enrollUploadMethod" : "#enrollCameraMethod").addClass("active");
    if (enrollmentMethod !== "camera" && enrollmentCameraStream) stopEnrollmentCamera();
    updateEnrollButton();
  });

  function updateEnrollButton() {
    const nameReady = Boolean($("#enrollName").val().trim());
    const uploadReady = enrollmentMethod === "upload" && uploadEnrollFiles.length > 0;
    const cameraReady = enrollmentMethod === "camera" && enrollmentAngleFiles.every(Boolean);
    $("#enrollButton").prop("disabled", !(nameReady && (uploadReady || cameraReady)));
  }

  function renderUploadEnrollFiles() {
    $("#enrollPreviewGrid").html(uploadEnrollFiles.map((file, index) => `
      <div class="enroll-preview-card">
        <img src="${URL.createObjectURL(file)}" alt="${escapeHtml(file.name)}">
        <button type="button" class="remove-preview remove-upload-preview" data-index="${index}" title="Remove image">
          <i class="bi bi-x"></i>
        </button>
      </div>`).join(""));
    updateEnrollButton();
  }

  $("#enrollInput").on("change", function () {
    const selected = Array.from(this.files || []);
    uploadEnrollFiles = uploadEnrollFiles.concat(selected);
    this.value = "";
    renderUploadEnrollFiles();
  });

  $(document).on("click", ".remove-upload-preview", function () {
    const index = Number($(this).attr("data-index"));
    uploadEnrollFiles.splice(index, 1);
    renderUploadEnrollFiles();
  });

  $("#enrollName").on("input", updateEnrollButton);

  const enrollmentAngles = [
    { title: "Front-facing", guide: "Look directly at the camera with a neutral expression." },
    { title: "Slightly turned left", guide: "Turn your face slightly to your left without moving the camera." },
    { title: "Slightly turned right", guide: "Turn your face slightly to your right without moving the camera." },
    { title: "Looking slightly upward", guide: "Lift your face slightly upward while keeping your eyes visible." },
    { title: "Looking slightly downward", guide: "Lower your face slightly downward while keeping your eyes visible." }
  ];

  function updateAngleInstruction() {
    let index = enrollmentAngleIndex;
    if (enrollmentAngleFiles.every(Boolean)) index = 4;
    const angle = enrollmentAngles[index];
    $("#angleNumber").text(`Angle ${index + 1} of 5`);
    $("#angleTitle").text(angle.title);
    $("#angleGuide").text(angle.guide);

    const captured = enrollmentAngleFiles.filter(Boolean).length;
    $("#angleProgressText").text(`${captured}/5 angles captured`);
    $("#angleProgressPercent").text(`${captured * 20}%`);
    $("#angleProgressFill").css("width", `${captured * 20}%`);

    $("#angleCaptureGrid").html(enrollmentAngles.map((item, position) => {
      const file = enrollmentAngleFiles[position];
      if (!file) {
        return `<div class="angle-capture-card empty"><span>${escapeHtml(item.title)}</span></div>`;
      }
      return `
        <div class="angle-capture-card">
          <img src="${URL.createObjectURL(file)}" alt="${escapeHtml(item.title)}">
          <button type="button" class="retake-angle" data-angle="${position}" title="Retake ${escapeHtml(item.title)}">
            <i class="bi bi-arrow-clockwise"></i>
          </button>
        </div>`;
    }).join(""));
    updateEnrollButton();
  }

  async function startEnrollmentCamera() {
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      showAlert("Camera access is not supported in this browser.", "danger");
      return;
    }
    try {
      enrollmentCameraStream = await navigator.mediaDevices.getUserMedia({
        video: { facingMode: "user", width: { ideal: 640 }, height: { ideal: 480 } },
        audio: false
      });
      const video = document.getElementById("enrollmentVideo");
      video.srcObject = enrollmentCameraStream;
      await video.play();
      $("#enrollmentCameraPlaceholder").hide();
      $("#startEnrollmentCamera").prop("disabled", true);
      $("#stopEnrollmentCamera").prop("disabled", false);
      $("#captureEnrollmentAngle").prop("disabled", false);
      updateAngleInstruction();
    } catch (error) {
      showAlert(error.name === "NotAllowedError" ? "Camera permission was denied." : "Could not start the camera.", "danger");
    }
  }

  function stopEnrollmentCamera() {
    if (enrollmentCameraStream) {
      enrollmentCameraStream.getTracks().forEach((track) => track.stop());
      enrollmentCameraStream = null;
    }
    const video = document.getElementById("enrollmentVideo");
    if (video) video.srcObject = null;
    $("#enrollmentCameraPlaceholder").show();
    $("#startEnrollmentCamera").prop("disabled", false);
    $("#stopEnrollmentCamera").prop("disabled", true);
    $("#captureEnrollmentAngle").prop("disabled", true);
  }

  $("#startEnrollmentCamera").on("click", startEnrollmentCamera);
  $("#stopEnrollmentCamera").on("click", stopEnrollmentCamera);
  window.addEventListener("beforeunload", stopEnrollmentCamera);

  $(document).on("click", ".retake-angle", function () {
    enrollmentAngleIndex = Number($(this).attr("data-angle"));
    enrollmentAngleFiles[enrollmentAngleIndex] = null;
    updateAngleInstruction();
  });

  $("#captureEnrollmentAngle").on("click", async function () {
    const video = document.getElementById("enrollmentVideo");
    const canvas = document.getElementById("enrollmentCaptureCanvas");
    if (!enrollmentCameraStream || video.readyState < 2) {
      showAlert("Wait until the camera preview is ready.", "warning");
      return;
    }

    canvas.width = 640;
    canvas.height = Math.round(canvas.width * video.videoHeight / video.videoWidth);
    const context = canvas.getContext("2d");
    context.drawImage(video, 0, 0, canvas.width, canvas.height);

    setButtonLoading($(this), true, "Checking face...");
    canvas.toBlob(async (blob) => {
      if (!blob) {
        setButtonLoading($(this), false, "Capture Face");
        showAlert("The captured frame could not be created.", "danger");
        return;
      }

      const formData = new FormData();
      formData.append("file", blob, "angle.jpg");
      formData.append("frame_skip", "0");
      try {
        const result = await apiRequest("/recognize/frame", { method: "POST", body: formData });
        if (!result.detected_face_count || result.detected_face_count !== 1) {
          showAlert(`Expected one clear face, detected ${result.detected_face_count || 0}.`, "danger");
          return;
        }

        const angle = enrollmentAngles[enrollmentAngleIndex];
        const file = new File([blob], `${angle.title.toLowerCase().replace(/[^a-z0-9]+/g, "-")}.jpg`, { type: "image/jpeg" });
        enrollmentAngleFiles[enrollmentAngleIndex] = file;
        enrollmentAngleIndex = enrollmentAngleFiles.findIndex((item) => item === null);
        if (enrollmentAngleIndex === -1) enrollmentAngleIndex = 4;
        updateAngleInstruction();
        toast(`${angle.title} captured.`, "success");
      } catch (error) {
        showAlert(error.message, "danger");
      } finally {
        setButtonLoading($(this), false, "Capture Face");
      }
    }, "image/jpeg", 0.85);
  });

  $("#enrollButton").on("click", async function () {
    const name = $("#enrollName").val().trim();
    if (!name) return;

    let files = [];
    if (enrollmentMethod === "upload") {
      files = uploadEnrollFiles.slice();
      if (!files.length) return;
    } else {
      if (!enrollmentAngleFiles.every(Boolean)) {
        showAlert("Capture all 5 angles before submitting.", "warning");
        return;
      }
      files = enrollmentAngleFiles.slice();
    }

    setButtonLoading($(this), true, "Enrolling...");
    try {
      for (let index = 0; index < files.length; index += 1) {
        const validateForm = new FormData();
        validateForm.append("file", files[index]);
        validateForm.append("frame_skip", "0");
        const validation = await apiRequest("/recognize/frame", {
          method: "POST",
          body: validateForm
        });
        if (!validation.detected_face_count || validation.detected_face_count !== 1) {
          throw new Error(
            `Image ${index + 1} must contain exactly one clear face. ` +
            `Detected ${validation.detected_face_count || 0}.`
          );
        }
      }

      const gallery = await apiRequest("/gallery");
      if (gallery.identities.some((item) => item.identity.toLowerCase() === name.toLowerCase())) {
        throw new Error(`Identity '${name}' already exists.`);
      }

      const firstForm = new FormData();
      firstForm.append("name", name);
      firstForm.append("file", files[0]);
      const firstResult = await apiRequest("/enroll", { method: "POST", body: firstForm });

      for (let index = 1; index < files.length; index += 1) {
        const addForm = new FormData();
        addForm.append("file", files[index]);
        await apiRequest("/gallery/" + encodeURIComponent(name) + "/images", {
          method: "POST",
          body: addForm
        });
      }

      toast(`Enrolled ${firstResult.identity} with ${files.length} images.`, "success");
      showAlert(`${firstResult.identity} was enrolled with ${files.length} embeddings.`, "success");
      $("#enrollName").val("");
      uploadEnrollFiles = [];
      enrollmentAngleFiles = [null, null, null, null, null];
      enrollmentAngleIndex = 0;
      $("#enrollPreviewGrid").empty();
      $("#enrollInput").val("");
      updateAngleInstruction();
      stopEnrollmentCamera();
      loadGallery();
    } catch (error) {
      showAlert(error.message, "danger");
      toast(error.message, "danger");
    } finally {
      setButtonLoading($(this), false, "Enroll Identity");
      $(this).prop("disabled", true);
    }
  });

  async function loadGallery() {
    try {
      const data = await apiRequest("/gallery");
      $("#identityCount").text(data.identity_count);
      $("#embeddingCount").text(data.embedding_count);
      if (!data.identities.length) {
        $("#galleryGrid").html('<div class="panel"><div class="empty-result"><i class="bi bi-person-plus"></i><p>No identities enrolled yet.</p></div></div>');
        return;
      }
      $("#galleryGrid").html(data.identities.map((item) => {
        const initial = escapeHtml(item.identity.charAt(0).toUpperCase());
        return `<article class="gallery-card">
          <div class="gallery-card-head"><div class="gallery-avatar">${initial}</div><button class="icon-button text-danger delete-gallery" data-name="${escapeHtml(item.identity)}" title="Delete identity"><i class="bi bi-trash3"></i></button></div>
          <h3>${escapeHtml(item.identity)}</h3>
          <p>${item.embedding_count} stored embedding${item.embedding_count === 1 ? "" : "s"}</p>
          <div class="gallery-actions">
            <label class="secondary-button add-gallery-image">Add image<input class="d-none gallery-file" type="file" accept="image/*" data-name="${escapeHtml(item.identity)}"></label>
          </div>
        </article>`;
      }).join(""));
    } catch (error) {
      showAlert(error.message, "danger");
      $("#galleryGrid").html(`<div class="unknown-alert">${escapeHtml(error.message)}</div>`);
    }
  }

  $(document).on("click", ".delete-gallery", async function () {
    const name = $(this).attr("data-name");
    if (!window.confirm(`Delete "${name}" and all of its stored embeddings?`)) return;
    try {
      await apiRequest("/gallery/" + encodeURIComponent(name), { method: "DELETE" });
      toast(`${name} was deleted.`, "success");
      loadGallery();
    } catch (error) {
      toast(error.message, "danger");
    }
  });

  $(document).on("change", ".gallery-file", async function () {
    const file = this.files[0];
    const name = $(this).attr("data-name");
    if (!file) return;
    const formData = new FormData();
    formData.append("file", file);
    try {
      const data = await apiRequest("/gallery/" + encodeURIComponent(name) + "/images", { method: "POST", body: formData });
      toast(`${data.identity} now has ${data.embedding_count} embeddings.`, "success");
      loadGallery();
    } catch (error) {
      toast(error.message, "danger");
    }
  });

  $("#refreshGallery").on("click", loadGallery);

  window.addEventListener("beforeunload", stopCamera);

  checkBackend();
  loadGallery();
  setInterval(checkBackend, 15000);
})();
