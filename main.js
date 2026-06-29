import { FilesetResolver, HandLandmarker, FaceLandmarker }
  from "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/vision_bundle.mjs";

const video       = document.getElementById("video");
const canvas      = document.getElementById("canvas");
const ctx         = canvas.getContext("2d");
const blurOverlay = document.getElementById("blur-overlay");
const peaceBadge  = document.getElementById("peace-badge");
const statusDot   = document.getElementById("status-dot");
const statusText  = document.getElementById("status-text");
const faceCount   = document.getElementById("face-count");
const startBtn    = document.getElementById("start-btn");

let handLandmarker, faceLandmarker;
let isPeace = false;

// Cache hasil deteksi terakhir
let lastHandLandmarks = [];
let lastFaceLandmarks = [];
let lastPeace = false;

function setStatus(state, text) {
  statusDot.className = "status-dot " + state;
  statusText.textContent = text;
}

function isPeaceGesture(landmarks) {
  const indexUp  = landmarks[8].y  < landmarks[6].y  - 0.02;
  const middleUp = landmarks[12].y < landmarks[10].y - 0.02;
  const ringDown  = landmarks[16].y > landmarks[14].y - 0.01;
  const pinkyDown = landmarks[20].y > landmarks[18].y - 0.01;
  return indexUp && middleUp && ringDown && pinkyDown;
}

async function initModels() {
  setStatus("loading", "Memuat model AI...");
  startBtn.disabled = true;

  const vision = await FilesetResolver.forVisionTasks(
    "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/wasm"
  );

  handLandmarker = await HandLandmarker.createFromOptions(vision, {
    baseOptions: {
      modelAssetPath: "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task",
      delegate: "GPU"
    },
    runningMode: "VIDEO",
    numHands: 2
  });

  faceLandmarker = await FaceLandmarker.createFromOptions(vision, {
    baseOptions: {
      modelAssetPath: "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task",
      delegate: "GPU"
    },
    runningMode: "VIDEO",
    numFaces: 4
  });

  setStatus("active", "Model siap");
  startBtn.disabled = false;
}

async function startCamera() {
  if (!handLandmarker) await initModels();

  try {
    const stream = await navigator.mediaDevices.getUserMedia({
      video: { width: 1280, height: 720, facingMode: "user" }
    });
    video.srcObject = stream;
    video.onloadedmetadata = () => {
      canvas.width  = video.videoWidth;
      canvas.height = video.videoHeight;
      startBtn.style.display = "none";
      setStatus("active", "Kamera aktif — deteksi berjalan");

      detectLoop();  // loop deteksi AI
      renderLoop();  // loop render canvas — terpisah
    };
  } catch (e) {
    setStatus("", "Gagal akses kamera: " + e.message);
    console.error(e);
  }
}

// Loop deteksi — secepat mungkin, pakai setTimeout agar tidak block render
async function detectLoop() {
  if (video.readyState < 2) {
    setTimeout(detectLoop, 10);
    return;
  }

  const nowMs = performance.now();

  const handResult = handLandmarker.detectForVideo(video, nowMs);
  const faceResult = faceLandmarker.detectForVideo(video, nowMs);

  lastHandLandmarks = handResult.landmarks ?? [];
  lastFaceLandmarks = faceResult.faceLandmarks ?? [];

  let peaceDetected = false;
  for (const lm of lastHandLandmarks) {
    if (isPeaceGesture(lm)) peaceDetected = true;
  }

  if (peaceDetected !== isPeace) {
    isPeace = peaceDetected;
    blurOverlay.classList.toggle("active", isPeace);
    peaceBadge.classList.toggle("visible", isPeace);
  }

  const numFaces = lastFaceLandmarks.length;
  faceCount.textContent = numFaces > 0 ? `${numFaces} wajah terdeteksi` : "Tidak ada wajah";

  // Langsung looping tanpa tunggu frame
  setTimeout(detectLoop, 0);
}

// Loop render — pakai requestAnimationFrame agar smooth 60fps
function renderLoop() {
  ctx.clearRect(0, 0, canvas.width, canvas.height);

  for (let i = 0; i < lastHandLandmarks.length; i++) {
    const lm = lastHandLandmarks[i];
    drawHand(lm, isPeaceGesture(lm));
  }

  for (const lm of lastFaceLandmarks) {
    drawFaceBox(lm);
  }

  requestAnimationFrame(renderLoop);
}

function drawHand(landmarks, isPeaceHand) {
  const W = canvas.width, H = canvas.height;
  const color = isPeaceHand ? "#a78bfa" : "#34d399";
  const connections = [
    [0,1],[1,2],[2,3],[3,4],
    [0,5],[5,6],[6,7],[7,8],
    [0,9],[9,10],[10,11],[11,12],
    [0,13],[13,14],[14,15],[15,16],
    [0,17],[17,18],[19,20],[19,20],
    [5,9],[9,13],[13,17]
  ];

  ctx.strokeStyle = color + "99";
  ctx.lineWidth = 2;
  for (const [a, b] of connections) {
    ctx.beginPath();
    ctx.moveTo(landmarks[a].x * W, landmarks[a].y * H);
    ctx.lineTo(landmarks[b].x * W, landmarks[b].y * H);
    ctx.stroke();
  }
  for (const lm of landmarks) {
    ctx.beginPath();
    ctx.arc(lm.x * W, lm.y * H, 4, 0, Math.PI * 2);
    ctx.fillStyle = color;
    ctx.fill();
  }
}

function drawFaceBox(landmarks) {
  const W = canvas.width, H = canvas.height;
  const xs = landmarks.map(l => l.x * W);
  const ys = landmarks.map(l => l.y * H);
  const minX = Math.min(...xs), maxX = Math.max(...xs);
  const minY = Math.min(...ys), maxY = Math.max(...ys);
  const pad = 10;

  ctx.strokeStyle = "#60a5fa88";
  ctx.lineWidth = 1.5;
  ctx.setLineDash([5, 4]);
  ctx.strokeRect(minX - pad, minY - pad, (maxX - minX) + pad * 2, (maxY - minY) + pad * 2);
  ctx.setLineDash([]);

  ctx.fillStyle = "#60a5fa";
  ctx.font = "bold 11px system-ui";
  ctx.fillText("Wajah", minX - pad + 4, minY - pad - 4);
}

startBtn.addEventListener("click", startCamera);
initModels();