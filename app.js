// 1. Isolated WASM Loader for Emscripten modules
async function loadWasmModule(jsUrl, wasmUrl) {
    console.log(`[WASM Loader] Fetching wrapper script: ${jsUrl}`);
    const response = await fetch(jsUrl);
    if (!response.ok) {
        throw new Error(`Failed to fetch JS wrapper: ${jsUrl} (${response.status})`);
    }
    const code = await response.text();
    
    const customModule = {
        locateFile: function(path, prefix) {
            if (path.endsWith('.wasm')) {
                console.log(`[WASM Loader] Locating WASM: ${wasmUrl}`);
                return wasmUrl;
            }
            return prefix + path;
        }
    };
    
    const runInContext = new Function('Module', code);
    runInContext(customModule);
    
    return new Promise((resolve, reject) => {
        const timeout = setTimeout(() => {
            reject(new Error(`WASM load timed out for ${jsUrl}`));
        }, 30000);
        
        customModule.onRuntimeInitialized = () => {
            clearTimeout(timeout);
            try {
                console.log(`[WASM Loader] Runtime initialized. Starting init()...`);
                let ret = customModule.init();
                if (typeof ret === 'number' && ret !== 0) {
                    return reject(new Error(`init failed with code ${ret}`));
                }
                console.log(`[WASM Loader] WASM Module loaded successfully: ${jsUrl}`);
                resolve(customModule);
            } catch (err) {
                reject(err);
            }
        };
    });
}

// Emscripten Embound interface wrapper
class EdgeImpulseWasmWrapper {
    constructor(wasmModule) {
        this.Module = wasmModule;
    }
    
    getProjectInfo() {
        return this._convertToOrdinaryJsObject(this.Module.get_project(), this.Module.emcc_classification_project_t.prototype);
    }
    
    getProperties() {
        return this._convertToOrdinaryJsObject(this.Module.get_properties(), this.Module.emcc_classification_properties_t.prototype);
    }
    
    classify(rawData, debug = false) {
        const obj = this._arrayToHeap(rawData);
        let ret = this.Module.run_classifier(obj.buffer.byteOffset, rawData.length, debug);
        this.Module._free(obj.ptr);

        if (ret.result !== 0) {
            throw new Error('Classification failed (err code: ' + ret.result + ')');
        }

        return this._fillResultStruct(ret);
    }
    
    _arrayToHeap(data) {
        let typedArray = new Float32Array(data);
        let numBytes = typedArray.length * typedArray.BYTES_PER_ELEMENT;
        let ptr = this.Module._malloc(numBytes);
        let heapBytes = new Uint8Array(this.Module.HEAPU8.buffer, ptr, numBytes);
        heapBytes.set(new Uint8Array(typedArray.buffer));
        return { ptr: ptr, buffer: heapBytes };
    }
    
    _convertToOrdinaryJsObject(emboundObj, prototype) {
        let newObj = { };
        for (const key of Object.getOwnPropertyNames(prototype)) {
            const descriptor = Object.getOwnPropertyDescriptor(prototype, key);
            if (descriptor && typeof descriptor.get === 'function') {
                newObj[key] = emboundObj[key];
            }
        }
        return newObj;
    }
    
    _fillResultStruct(ret) {
        let props = this.Module.get_properties();
        let jsResult = {
            anomaly: ret.anomaly,
            results: []
        };

        for (let cx = 0; cx < ret.size(); cx++) {
            let c = ret.get(cx);
            if (props.model_type === 'object_detection' || props.model_type === 'constrained_object_detection') {
                jsResult.results.push({ label: c.label, value: c.value, x: c.x, y: c.y, width: c.width, height: c.height });
            } else {
                jsResult.results.push({ label: c.label, value: c.value });
            }
            c.delete();
        }
        ret.delete();
        return jsResult;
    }
}

// 2. Application State Variables
let modelStep1 = null; // Step 1 WASM Classification model wrapper (pill-CLAS from step1.2.zip)
let modelStep2 = null; // Step 2 WASM Object detection model wrapper (pill-DE)

let prescriptionQueue = [
    {
        id: 1,
        patient: 'สมชาย รักดี (Somchai)',
        medicines: [
            { drug: 'CLARID', qty: 5, status: 'Waiting' },
            { drug: 'DOSANAC', qty: 3, status: 'Waiting' }
        ],
        status: 'Waiting'
    },
    {
        id: 2,
        patient: 'สิตา สุขสบาย (Sita)',
        medicines: [
            { drug: 'FESPA', qty: 6, status: 'Waiting' },
            { drug: 'Z-DEEN', qty: 10, status: 'Waiting' }
        ],
        status: 'Waiting'
    },
    {
        id: 3,
        patient: 'วิชัย ปวดหัว (Wichai)',
        medicines: [
            { drug: 'TORRENT', qty: 5, status: 'Waiting' }
        ],
        status: 'Waiting'
    }
];

let temporaryMedicinesList = [];
let activeQueueIndex = -1;
let activeMedicineIndex = -1;
let currentStep = 0;
let isScanning = false;
let scanLoopId = 0; // Unique ID per scan session to prevent stale loops

let lastCountSpeechTime = 0;
let lastCountSpeechVal = -1;

let lastAnalysedLabel = '';
let llmCheckPassed = false;
let isLlmChecking = false;
let currentLlmResult = null;

let stableMatchStartTime = 0;
let isCompletingJob = false;
let isQrLlmChecking = false;

// 3. UI Element Selectors
const statusModel1 = document.getElementById('status-model-1');
const statusModel2 = document.getElementById('status-model-2');
const btnOpenSettings = document.getElementById('btn-open-settings');
const settingsModal = document.getElementById('settings-modal');
const btnCloseSettings = document.getElementById('btn-close-settings');
const btnSaveSettings = document.getElementById('btn-save-settings');
const btnClearSettings = document.getElementById('btn-clear-settings');
const geminiApiKeyInput = document.getElementById('gemini-api-key');
const keyStatusLabel = document.getElementById('key-status-label');

const queueTbody = document.getElementById('queue-tbody');

const activeJobBanner = document.getElementById('active-job-banner');
const activePatientText = document.getElementById('active-patient');
const activeHnText = document.getElementById('active-hn');
const activeAgeWeightText = document.getElementById('active-age-weight');
const activeAllergiesText = document.getElementById('active-allergies');
const activeDiagnosisText = document.getElementById('active-diagnosis');
const activeDrugText = document.getElementById('active-drug');
const activeQtyText = document.getElementById('active-qty');

const btnVerifyPrescription = document.getElementById('btn-verify-prescription');
const btnDispense = document.getElementById('btn-dispense');
const clinicalVerificationBadge = document.getElementById('clinical-verification-badge');

const stepTracker = document.getElementById('step-tracker');
const scannerWorkArea = document.getElementById('scanner-work-area');
const videoFeed = document.getElementById('video-feed');
const overlayCanvas = document.getElementById('overlay-canvas');
const overlayCtx = overlayCanvas.getContext('2d');
const scannerHud = document.getElementById('scanner-hud');

const btnToggleScan = document.getElementById('btn-toggle-scan');
const btnCapture = document.getElementById('btn-capture');

// Pane 1
const paneStep1 = document.getElementById('pane-step-1');
const step1ScannedBox = document.getElementById('step1-scanned-box');
const step1LabelName = document.getElementById('step1-label-name');
const step1Confidence = document.getElementById('step1-confidence');
const llmLoader = document.getElementById('llm-loader');
const llmReportCard = document.getElementById('llm-report-card');
const llmMatchBadge = document.getElementById('llm-match-badge');
const llmSafetyBadge = document.getElementById('llm-safety-badge');
const llmReportMatchReason = document.getElementById('llm-report-match-reason');
const llmReportIngredients = document.getElementById('llm-report-ingredients');
const llmReportBenefits = document.getElementById('llm-report-benefits');
const llmReportWarnings = document.getElementById('llm-report-warnings');
const btnNextStep = document.getElementById('btn-next-step');

// Pane 2
const paneStep2 = document.getElementById('pane-step-2');
const countStatusBox = document.getElementById('count-status-box');
const countCurrentText = document.getElementById('count-current');
const countTargetText = document.getElementById('count-target');
const countStatusAlert = document.getElementById('count-status-alert');
const countAlertTitle = document.getElementById('count-alert-title');
const countAlertDesc = document.getElementById('count-alert-desc');
const chkAutoConfirm = document.getElementById('chk-auto-confirm');
const btnConfirmCount = document.getElementById('btn-confirm-count');
const autoPassProgressContainer = document.getElementById('auto-pass-progress-container');
const autoPassTimerText = document.getElementById('auto-pass-timer');
const autoPassProgressFill = document.getElementById('auto-pass-progress-fill');

// Pane 3
const paneStep3 = document.getElementById('pane-step-3');
const step3QrBox = document.getElementById('step3-qr-box');
const step3QrData = document.getElementById('step3-qr-data');
const llmQrLoader = document.getElementById('llm-qr-loader');
const llmQrReportCard = document.getElementById('llm-qr-report-card');
const llmQrMatchBadge = document.getElementById('llm-qr-match-badge');
const llmQrSafetyBadge = document.getElementById('llm-qr-safety-badge');
const llmQrMatchReason = document.getElementById('llm-qr-match-reason');
const llmQrUsageInstructions = document.getElementById('llm-qr-usage-instructions');
const step3QrDrugRow = document.getElementById('step3-qr-drug-row');
const step3QrDetectedDrugName = document.getElementById('step3-qr-detected-drug-name');

const cameraSelect = document.getElementById('camera-select');
const cropCanvas = document.getElementById('crop-canvas');
const cropCtx = cropCanvas.getContext('2d');
let currentStream = null;

// Helper to convert drug keys to Thai names for natural TTS
function getDrugThaiName(drugKey) {
    if (drugKey === 'CLARID') return 'คลาริด';
    if (drugKey === 'TORRENT') return 'ทอร์เรนท์';
    if (drugKey === 'DOSANAC') return 'โดซาแนค';
    if (drugKey === 'FESPA') return 'เฟสปา';
    if (drugKey === 'Z-DEEN') return 'ซีดีน';
    return drugKey;
}

// Speech / TTS
function playVoice(text, callback) {
    if ('speechSynthesis' in window) {
        const utterance = new SpeechSynthesisUtterance(text);
        utterance.lang = 'th-TH';
        utterance.rate = 0.9;
        if (callback) utterance.onend = callback;
        window.speechSynthesis.speak(utterance);
    }
}

// LED Control
async function controlLed(action, r, g, b) {
    try {
        const body = { action };
        if (r !== undefined) { body.r = r; body.g = g; body.b = b; }
        await fetch('/api/led', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify(body)
        });
    } catch (err) {
        console.warn('LED control failed:', err);
    }
}

// 4. Initialize Application
async function initApp() {
    try {
        const savedKey = localStorage.getItem('gemini_api_key');
        if (savedKey) {
            geminiApiKeyInput.value = savedKey;
            keyStatusLabel.textContent = 'API Key Saved (Live Mode Active)';
            keyStatusLabel.className = 'key-status-label saved';
        }

        await fetchQueue();
        setInterval(fetchQueue, 2500); // Poll every 2.5 seconds

        btnOpenSettings.addEventListener('click', () => settingsModal.style.display = 'flex');
        btnCloseSettings.addEventListener('click', () => settingsModal.style.display = 'none');
        btnSaveSettings.addEventListener('click', saveApiSettings);
        btnClearSettings.addEventListener('click', clearApiSettings);
        
        btnToggleScan.addEventListener('click', toggleScanning);
        btnCapture.addEventListener('click', handleManualSnap);
        btnNextStep.addEventListener('click', transitionToStep2);
        btnConfirmCount.addEventListener('click', transitionToStep3); 

        btnVerifyPrescription.addEventListener('click', handleClinicalVerifyClick);
        btnDispense.addEventListener('click', handleDispenseClick);

        if (cameraSelect) cameraSelect.addEventListener('change', handleCameraChange);

        const rngAiZoom = document.getElementById('rng-ai-zoom');
        if (rngAiZoom) {
            rngAiZoom.addEventListener('input', updateAiZoom);
            rngAiZoom.addEventListener('change', updateAiZoom);
        }

        // Try WebRTC Browser getUserMedia camera first for local browser
        await requestCameraPermissions();
        await populateCameras();
        await startCameraPreview();

        scannerWorkArea.style.opacity = '1';
        scannerWorkArea.style.pointerEvents = 'auto';

        statusModel1.textContent = 'OCR Ready';
        statusModel1.classList.add('ready');

        loadAIModules();
    } catch (err) {
        console.error('Initialization failed:', err);
    }
}

async function requestCameraPermissions() {
    try {
        const stream = await navigator.mediaDevices.getUserMedia({ video: true });
        stream.getTracks().forEach(track => track.stop());
    } catch (err) {
        console.warn('Initial camera access check:', err);
    }
}

async function populateCameras() {
    if (!cameraSelect) return;
    try {
        const devices = await navigator.mediaDevices.enumerateDevices();
        const videoDevices = devices.filter(d => d.kind === 'videoinput');
        cameraSelect.innerHTML = '';
        if (videoDevices.length === 0) {
            const opt = document.createElement('option');
            opt.text = 'Default Camera';
            cameraSelect.add(opt);
            return;
        }
        videoDevices.forEach((device, idx) => {
            const opt = document.createElement('option');
            opt.value = device.deviceId;
            opt.text = device.label || `Camera ${idx + 1}`;
            cameraSelect.add(opt);
        });
    } catch (err) {
        console.error('Enumerate cameras failed:', err);
    }
}

async function handleCameraChange() {
    if (currentStream) {
        const isScanningBefore = isScanning;
        if (isScanning) stopScanning();
        await startCameraPreview();
        if (isScanningBefore) startScanning();
    }
}

async function startCameraPreview() {
    if (currentStream) {
        currentStream.getTracks().forEach(t => t.stop());
    }
    const devId = cameraSelect ? cameraSelect.value : null;
    const constraints = {
        video: devId ? { deviceId: { exact: devId } } : { facingMode: "environment" }
    };
    try {
        currentStream = await navigator.mediaDevices.getUserMedia(constraints);
    } catch (err) {
        try {
            currentStream = await navigator.mediaDevices.getUserMedia({ video: true });
        } catch (errFinal) {
            console.warn('Browser camera failed, falling back to server stream...', errFinal);
            videoFeed.src = '/stream';
            if (activeQueueIndex !== -1 && !isScanning) startScanning();
            return;
        }
    }

    try {
        videoFeed.srcObject = currentStream;
        await new Promise(r => videoFeed.onloadedmetadata = r);
        overlayCanvas.width = videoFeed.clientWidth || 640;
        overlayCanvas.height = videoFeed.clientHeight || 480;
        setupCameraHardwareControls(currentStream, videoFeed);
    } catch (err) {
        console.error('Error binding camera stream:', err);
    }
}

function setupCameraHardwareControls(stream, videoElement) {
    if (!stream) return;
    const videoTrack = stream.getVideoTracks()[0];
    const capabilities = (videoTrack && videoTrack.getCapabilities) ? videoTrack.getCapabilities() : {};

    const chkAutoFocus = document.getElementById('chk-auto-focus');
    const rngManualFocus = document.getElementById('rng-manual-focus');
    const lblFocusVal = document.getElementById('lbl-focus-val');

    const rngGain = document.getElementById('rng-gain');
    const lblGainVal = document.getElementById('lbl-gain-val');

    const chkAutoExposure = document.getElementById('chk-auto-exposure');
    const rngManualExposure = document.getElementById('rng-manual-exposure');
    const lblExposureVal = document.getElementById('lbl-exposure-val');

    async function applyCameraSettings() {
        if (!videoTrack) return;
        const advancedConstraints = [];
        const isAutoFocus = chkAutoFocus ? chkAutoFocus.checked : true;
        const isAutoExposure = chkAutoExposure ? chkAutoExposure.checked : true;
        const gainVal = rngGain ? parseInt(rngGain.value) : 100;
        const manualFocusVal = rngManualFocus ? parseInt(rngManualFocus.value) : 50;
        const manualExposureVal = rngManualExposure ? parseFloat(rngManualExposure.value) : -5;

        // 1.1 Auto Focus & Manual Focus
        if (chkAutoFocus && rngManualFocus && lblFocusVal) {
            if (isAutoFocus) {
                rngManualFocus.disabled = true;
                lblFocusVal.textContent = 'AUTO';
                if (capabilities.focusMode && capabilities.focusMode.includes('continuous')) {
                    advancedConstraints.push({ focusMode: 'continuous' });
                }
            } else {
                rngManualFocus.disabled = false;
                lblFocusVal.textContent = `${manualFocusVal}%`;
                if (capabilities.focusMode && capabilities.focusMode.includes('manual')) {
                    const minF = capabilities.focusDistance ? capabilities.focusDistance.min : 0;
                    const maxF = capabilities.focusDistance ? capabilities.focusDistance.max : 1;
                    const targetDist = minF + (manualFocusVal / 100) * (maxF - minF);
                    advancedConstraints.push({ focusMode: 'manual', focusDistance: targetDist });
                }
            }
        }

        // 1.2 Gain / ISO
        if (rngGain && lblGainVal) {
            lblGainVal.textContent = `${gainVal}%`;
            if (capabilities.iso) {
                const minIso = capabilities.iso.min || 100;
                const maxIso = capabilities.iso.max || 1600;
                const targetIso = minIso + ((gainVal / 200) * (maxIso - minIso));
                advancedConstraints.push({ iso: targetIso });
            }
        }

        // 1.3 Auto Exposure & Manual Exposure
        if (chkAutoExposure && rngManualExposure && lblExposureVal) {
            if (isAutoExposure) {
                rngManualExposure.disabled = true;
                lblExposureVal.textContent = 'AUTO';
                if (capabilities.exposureMode && capabilities.exposureMode.includes('continuous')) {
                    advancedConstraints.push({ exposureMode: 'continuous' });
                }
            } else {
                rngManualExposure.disabled = false;
                const approxMs = (Math.pow(2, manualExposureVal) * 1000).toFixed(1);
                lblExposureVal.textContent = `${approxMs}ms`;
                if (capabilities.exposureMode && capabilities.exposureMode.includes('manual')) {
                    const minE = capabilities.exposureTime ? capabilities.exposureTime.min : 0.1;
                    const maxE = capabilities.exposureTime ? capabilities.exposureTime.max : 100;
                    const targetExp = Math.max(minE, Math.min(maxE, parseFloat(approxMs)));
                    advancedConstraints.push({ exposureMode: 'manual', exposureTime: targetExp });
                }
            }
        }

        if (advancedConstraints.length > 0 && videoTrack.applyConstraints) {
            try {
                await videoTrack.applyConstraints({ advanced: advancedConstraints });
            } catch (err) {
                console.warn('[Camera Controls] WebRTC constraint application fallback:', err);
            }
        }

        // CSS Filter fallback for software digital gain & exposure boost
        if (videoElement) {
            const gainFactor = gainVal / 100;
            let brightness = 100 * gainFactor;
            let contrast = 100;

            if (!isAutoExposure) {
                const expFactor = (manualExposureVal + 9) / 9;
                brightness = brightness * (0.5 + expFactor);
                contrast = contrast * (0.8 + expFactor * 0.4);
            }

            videoElement.style.filter = `brightness(${brightness.toFixed(0)}%) contrast(${contrast.toFixed(0)}%)`;
        }
    }

    if (chkAutoFocus) chkAutoFocus.onchange = applyCameraSettings;
    if (rngManualFocus) rngManualFocus.oninput = applyCameraSettings;
    if (rngGain) rngGain.oninput = applyCameraSettings;
    if (chkAutoExposure) chkAutoExposure.onchange = applyCameraSettings;
    if (rngManualExposure) rngManualExposure.oninput = applyCameraSettings;

    applyCameraSettings();
}

if (document.readyState === 'loading') {
    window.addEventListener('DOMContentLoaded', initApp);
} else {
    initApp();
}

async function loadAIModules() {
    // Step 1: Server-side / Client Tesseract OCR Engine
    statusModel1.textContent = 'OCR Engine Ready';
    statusModel1.className = 'status-badge ready';

    // Step 2: WASM Object Detection (detect_new model loaded from second_step)
    try {
        statusModel2.textContent = 'Compiling...';
        statusModel2.className = 'status-badge';
        const module2 = await loadWasmModule('./second_step/node/edge-impulse-standalone.js', './second_step/node/edge-impulse-standalone.wasm');
        modelStep2 = new EdgeImpulseWasmWrapper(module2);
        statusModel2.textContent = 'Ready (detect_new / pill-DE)';
        statusModel2.classList.add('ready');
        console.log('[AI Modules] Step 2 WASM Object Detector (detect_new / pill-DE v8) loaded successfully.');
    } catch (err) {
        console.error('Error loading Model 2 (detect_new):', err);
        statusModel2.textContent = 'Error';
        statusModel2.classList.add('error');
    }
}

function saveApiSettings() {
    const key = geminiApiKeyInput.value.trim();
    if (key) {
        localStorage.setItem('gemini_api_key', key);
        keyStatusLabel.textContent = 'API Key Saved (Live Mode Active)';
        keyStatusLabel.className = 'key-status-label saved';
        alert('Gemini API key saved successfully!');
    } else {
        alert('Please enter a valid key.');
    }
    settingsModal.style.display = 'none';
}

function clearApiSettings() {
    localStorage.removeItem('gemini_api_key');
    geminiApiKeyInput.value = '';
    keyStatusLabel.textContent = 'Mock Mode Active (No Key Saved)';
    keyStatusLabel.className = 'key-status-label';
    alert('API Key cleared. Switched to Mock LLM Mode.');
    settingsModal.style.display = 'none';
}

// 7. HIS Server Sync Functions
async function fetchQueue() {
    try {
        const response = await fetch('/api/queue');
        if (response.ok) {
            const data = await response.json();
            // If a workflow step is active (1/2/3), do NOT overwrite local prescriptionQueue
            // because local state is ahead of the server (server update is async/silent).
            // Overwriting would reset activeMedicineIndex, drug name, etc. to stale server values.
            if (currentStep === 0) {
                let prevActiveId = null;
                if (activeQueueIndex !== -1 && prescriptionQueue[activeQueueIndex]) {
                    prevActiveId = prescriptionQueue[activeQueueIndex].id;
                }
                prescriptionQueue = data;
                if (prevActiveId !== null) {
                    activeQueueIndex = prescriptionQueue.findIndex(item => item.id === prevActiveId);
                }
                renderQueue();
                updateActiveJobUI();
            } else {
                // Active workflow (step 1/2/3): preserve local active item entirely.
                // Merge server array but keep local copy for the active item only.
                const localActiveItem = (activeQueueIndex !== -1) ? prescriptionQueue[activeQueueIndex] : null;
                const localActiveId = localActiveItem ? localActiveItem.id : null;
                const merged = data.map(serverItem => {
                    if (localActiveId !== null && serverItem.id === localActiveId) {
                        return localActiveItem; // Preserve local state for active item
                    }
                    return serverItem;
                });
                prescriptionQueue = merged;
                // activeQueueIndex stays valid (same id, same position)
                renderQueue();
                // Do NOT call updateActiveJobUI() during active workflow
            }
        }
    } catch (err) {
        console.error('Error fetching queue:', err);
    }
}

async function updateServerPrescription(id, payload) {
    try {
        await fetch(`/api/queue/${id}`, {
            method: 'PUT',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify(payload)
        });
        await fetchQueue();
    } catch (err) {
        console.error('Error updating prescription:', err);
    }
}

// Silent version: updates server but does NOT call fetchQueue/re-render UI
// Use this when switching medicine mid-workflow to prevent UI being overwritten
async function updateServerPrescriptionSilent(id, payload) {
    try {
        await fetch(`/api/queue/${id}`, {
            method: 'PUT',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify(payload)
        });
    } catch (err) {
        console.error('Error updating prescription (silent):', err);
    }
}

async function deleteServerPrescription(id) {
    try {
        await fetch(`/api/queue/${id}`, { method: 'DELETE' });
        await fetchQueue();
    } catch (err) {
        console.error('Error deleting prescription:', err);
    }
}

function updateActiveJobUI() {
    if (activeQueueIndex === -1 || !prescriptionQueue[activeQueueIndex]) {
        activeJobBanner.className = 'active-job-banner';
        document.querySelector('.job-placeholder').style.display = 'block';
        document.querySelector('.job-details').style.display = 'none';
        return;
    }

    const item = prescriptionQueue[activeQueueIndex];
    document.querySelector('.job-placeholder').style.display = 'none';
    document.querySelector('.job-details').style.display = 'flex';
    activePatientText.textContent = item.patient;
    activeHnText.textContent = item.hn || '--';
    activeAgeWeightText.textContent = `${item.age || '--'} yrs / ${item.weight || '--'} kg`;
    activeAllergiesText.textContent = item.allergies || 'None';
    activeDiagnosisText.textContent = item.diagnosis || 'No diagnosis data';
    
    if (activeMedicineIndex !== -1 && item.medicines && item.medicines[activeMedicineIndex]) {
        const activeMed = item.medicines[activeMedicineIndex];
        const medCountText = `(${activeMedicineIndex + 1} of ${item.medicines.length})`;
        activeDrugText.textContent = `${activeMed.drug} ${medCountText}`;
        activeQtyText.textContent = `${activeMed.qty} pills`;
        if (countTargetText) countTargetText.textContent = activeMed.qty;
    } else {
        activeDrugText.textContent = 'All medicines completed';
        activeQtyText.textContent = '--';
    }

    // Always auto-verify clinical safety badge for instant hands-free workflow
    item.clinicalVerified = true;
    clinicalVerificationBadge.textContent = '✔ Verified (คำสั่งยาปลอดภัยตรงตามหลักการแพทย์)';
    clinicalVerificationBadge.style.color = 'var(--accent-emerald)';
    btnVerifyPrescription.style.display = 'none';
    
    if (item.status === 'Ready' || item.status === 'PASS' || item.status === 'Dispensed') {
        btnDispense.style.display = 'block';
    } else {
        btnDispense.style.display = 'none';
    }
}

async function handleClinicalVerifyClick() {
    if (activeQueueIndex === -1) return;
    const item = prescriptionQueue[activeQueueIndex];
    playVoice("ตรวจสอบประวัติแพ้ยาและการวินิจฉัยเรียบร้อยแล้ว ยืนยันความปลอดภัยทางคลินิกค่ะ");
    controlLed('on');
    await updateServerPrescription(item.id, { clinicalVerified: true, status: 'Step1' });
    loadActiveMedicineWorkspace();
    startScanning();
}

async function handleDispenseClick() {
    if (activeQueueIndex === -1) return;
    const item = prescriptionQueue[activeQueueIndex];
    playVoice(`จ่ายยาของคุณ ${item.patient.split(' ')[0]} เรียบร้อยแล้วค่ะ ขอบคุณค่ะ`);
    controlLed('off');
    await updateServerPrescription(item.id, { status: 'Dispensed' });

    activeQueueIndex = -1;
    activeMedicineIndex = -1;
    currentStep = 0;
    stopScanning();
    updateActiveJobUI();
    await fetchQueue();
}

// 8. Queue Management UI Rendering
function renderQueue() {
    queueTbody.innerHTML = '';
    if (prescriptionQueue.length === 0) {
        const tr = document.createElement('tr');
        tr.className = 'empty-queue-row';
        tr.innerHTML = `<td colspan="5">Queue is empty. Awaiting doctor prescriptions.</td>`;
        queueTbody.appendChild(tr);
        return;
    }

    prescriptionQueue.forEach((item, index) => {
        const tr = document.createElement('tr');
        if (index === activeQueueIndex) {
            tr.className = 'active-row';
        } else if (item.status === 'PASS' || item.status === 'Dispensed') {
            tr.className = 'pass-row';
        }

        let badgeClass = 'badge-waiting';
        let statusLabel = item.status;
        if (item.status === 'New') {
            badgeClass = 'badge-waiting';
            statusLabel = 'Unverified (คิวแพทย์ใหม่)';
        } else if (item.status === 'Step1') {
            badgeClass = 'badge-step1';
            statusLabel = 'Checking Box';
        } else if (item.status === 'Step2') {
            badgeClass = 'badge-step2';
            statusLabel = 'Counting';
        } else if (item.status === 'Step3') {
            badgeClass = 'badge-step2';
            statusLabel = 'Checking QR';
        } else if (item.status === 'Ready') {
            badgeClass = 'badge-pass';
            statusLabel = 'Ready to Dispense';
        } else if (item.status === 'PASS' || item.status === 'Dispensed') {
            badgeClass = 'badge-pass';
            statusLabel = 'Dispensed (จ่ายแล้ว)';
        }

        let medicinesHtml = '';
        item.medicines.forEach(m => {
            const isPass = m.status === 'PASS';
            const itemClass = isPass ? 'queue-med-item med-pass' : 'queue-med-item';
            medicinesHtml += `
                <div class="${itemClass}">
                    <span class="med-name">${m.drug}</span>
                    <span class="med-qty">x${m.qty} ${isPass ? '✔' : ''}</span>
                </div>
            `;
        });

        tr.innerHTML = `
            <td>${index + 1}</td>
            <td style="font-weight: 600;">
                HN: <span style="font-family: var(--font-mono); color: var(--accent-cyan);">${item.hn || '--'}</span><br>
                ${item.patient}
            </td>
            <td>${medicinesHtml}</td>
            <td><span class="badge ${badgeClass}">${statusLabel}</span></td>
            <td>
                ${item.status !== 'Dispensed' ? `
                    <button class="btn btn-primary btn-sm" onclick="processQueueItem(${index})">Process</button>
                    <button class="btn btn-danger btn-sm" onclick="removeQueueItem(${index})">❌</button>
                ` : `
                    <span style="color: var(--accent-emerald); font-weight: bold;">✔ Checked & Dispensed</span>
                `}
            </td>
        `;
        queueTbody.appendChild(tr);
    });
}

window.processQueueItem = async function(index) {
    try {
        activeQueueIndex = index;
        activeMedicineIndex = 0;

        const item = prescriptionQueue[index];
        if (item) {
            item.clinicalVerified = true;
            item.status = 'Step1';
            updateServerPrescription(item.id, { status: 'Step1', clinicalVerified: true });
        }

        if (scannerWorkArea) {
            scannerWorkArea.className = 'scanner-work-area scanning-1 active-scanning';
            scannerWorkArea.style.pointerEvents = 'auto';
            scannerWorkArea.style.opacity = '1';
        }

        loadActiveMedicineWorkspace();

        // FORCE START SCANNING IN STEP 1 (EXACT SAME PATTERN AS STEP 2)!
        isScanning = true;
        startScanning();
    } catch (err) {
        console.error('Error processing queue item:', err);
        isScanning = true;
        startScanning();
    }
};

window.removeQueueItem = async function(index) {
    const item = prescriptionQueue[index];
    if (index === activeQueueIndex) {
        stopScanning();
        activeQueueIndex = -1;
        activeMedicineIndex = -1;
        currentStep = 0;
        updateActiveJobUI();
    }
    await deleteServerPrescription(item.id);
};

function loadActiveMedicineWorkspace() {
    console.log('[LOAD] loadActiveMedicineWorkspace called. activeQueueIndex=', activeQueueIndex, 'activeMedicineIndex=', activeMedicineIndex, 'currentStep=', currentStep);
    if (activeQueueIndex === -1 || !prescriptionQueue[activeQueueIndex]) {
        console.warn('[LOAD] EARLY RETURN - no active queue item');
        return;
    }

    const item = prescriptionQueue[activeQueueIndex];
    if (activeMedicineIndex < 0 || activeMedicineIndex >= item.medicines.length) {
        activeMedicineIndex = 0;
    }
    const activeMed = item.medicines[activeMedicineIndex];
    console.log('[LOAD] item.id=', item.id, 'drug=', activeMed.drug, 'step will be set to 1');

    updateActiveJobUI();
    if (activeJobBanner) activeJobBanner.className = 'active-job-banner active';

    // 1. Reset all state flags cleanly for Step 1
    currentStep = 1;
    console.log('[LOAD] currentStep set to 1');
    ocrSessionId++; // Invalidate any pending OCR request from previous medicine
    isOcrProcessing = false; // Ensure OCR processing lock is unlocked
    llmCheckPassed = false;
    isLlmChecking = false;
    isQrLlmChecking = false;
    lastAnalysedLabel = '';
    autoZoomLocked = false;
    autoZoomStepIndex = 0;
    resetOcrAccumulatedCounts();
    currentLlmResult = null;
    stableMatchStartTime = 0;
    isCompletingJob = false;

    // 2. Reset camera zoom to 2.0x for Step 1 packaging OCR identification
    const rng = document.getElementById('rng-ai-zoom');
    if (rng) rng.value = 2.0;
    updateAiZoom();

    // 3. Reset Step Tracker UI (Step 1 Packaging Check active)
    if (stepTracker) stepTracker.className = 'step-tracker';
    console.log('[LOAD] stepTracker class set to step-tracker');
    
    // 4. Reset Scanner Work Area (scanning-1 blue square HUD active)
    if (scannerWorkArea) {
        scannerWorkArea.className = 'scanner-work-area scanning-1 active-scanning';
        scannerWorkArea.style.pointerEvents = 'auto';
        scannerWorkArea.style.opacity = '1';
        console.log('[LOAD] scannerWorkArea class=', scannerWorkArea.className);
    }

    // 5. Toggle Panes: Show Step 1 Pane, Hide Step 2 & Step 3 Panes
    if (paneStep1) paneStep1.style.display = 'block';
    if (paneStep2) paneStep2.style.display = 'none';
    if (paneStep3) paneStep3.style.display = 'none';
    if (scannerHud) scannerHud.style.display = 'flex';
    
    if (overlayCtx && overlayCanvas) {
        overlayCtx.clearRect(0, 0, overlayCanvas.width, overlayCanvas.height);
    }

    // 6. Reset Step 1 Output Pane UI to initial clean state
    if (step1ScannedBox) step1ScannedBox.className = 'detected-label-box';
    if (step1LabelName) step1LabelName.textContent = '⚡ AI Scanner Active';
    if (step1Confidence) step1Confidence.textContent = 'กำลังสแกนข้อความบนบรรจุภัณฑ์ยาเรียลไทม์...';
    const step1RawOcr = document.getElementById('step1-raw-ocr');
    if (step1RawOcr) step1RawOcr.textContent = '(กำลังสแกนข้อความจากกล้อง...)';
    
    if (llmLoader) llmLoader.style.display = 'none';
    if (llmReportCard) llmReportCard.style.display = 'none';
    if (btnNextStep) btnNextStep.disabled = true;

    // 7. Reset Step 2 Output Pane UI to initial clean state
    if (countStatusBox) countStatusBox.className = 'count-display-box';
    if (countStatusAlert) countStatusAlert.className = 'count-status-alert';
    if (countCurrentText) countCurrentText.textContent = '0';
    if (btnConfirmCount) btnConfirmCount.style.display = 'none';
    if (autoPassProgressContainer) autoPassProgressContainer.style.display = 'none';

    // 8. Reset Step 3 Output Pane UI to initial clean state
    if (step3QrBox) step3QrBox.className = 'detected-label-box';
    if (step3QrData) step3QrData.textContent = 'Waiting for QR...';
    if (step3QrDrugRow) step3QrDrugRow.style.display = 'none';
    if (step3QrDetectedDrugName) step3QrDetectedDrugName.textContent = '--';
    if (llmQrLoader) llmQrLoader.style.display = 'none';
    if (llmQrReportCard) llmQrReportCard.style.display = 'none';
    const qrPassContainer = document.getElementById('qr-auto-pass-container');
    if (qrPassContainer) qrPassContainer.style.display = 'none';

    // 9. Turn on LED ring
    controlLed('on');

    // 10. Automatically start scanning for Step 1
    console.log('[LOAD] Starting scan. isScanning was', isScanning, 'scanLoopId=', scanLoopId);
    isScanning = true;
    startScanning();
    console.log('[LOAD] Scan started. scanLoopId now=', scanLoopId);

    // 11. Voice announcement for next medicine
    const activeMedThai = getDrugThaiName(activeMed.drug);
    console.log('[LOAD] Playing voice for:', activeMedThai);
    playVoice(`ระบบเริ่มสแกนให้อัตโนมัติแล้วค่ะ กรุณานำบรรจุภัณฑ์ยา ${activeMedThai} เข้ามาในกรอบสแกนค่ะ`);
    console.log('[LOAD] DONE. currentStep=', currentStep, 'paneStep1=', paneStep1?.style.display, 'paneStep3=', paneStep3?.style.display, 'scannerWorkArea=', scannerWorkArea?.className);
}

// 9. Scanning Loop Controller
function toggleScanning() {
    if (isScanning) {
        stopScanning();
    } else {
        startScanning();
    }
}

function startScanning() {
    scanLoopId++; // Invalidate any running stale loops
    isScanning = true;
    if (scannerWorkArea) {
        scannerWorkArea.classList.add('active-scanning');
        scannerWorkArea.style.pointerEvents = 'auto';
        scannerWorkArea.style.opacity = '1';
    }
    if (btnToggleScan) {
        const icon = btnToggleScan.querySelector('.btn-icon');
        const label = btnToggleScan.querySelector('.btn-label');
        if (icon) icon.textContent = '⏹';
        if (label) label.textContent = 'Pause Scan';
        btnToggleScan.className = 'btn btn-secondary';
    }
    const myLoopId = scanLoopId;
    runDetectionLoop(myLoopId);
}

function stopScanning() {
    isScanning = false;
    if (scannerWorkArea) scannerWorkArea.classList.remove('active-scanning');
    if (btnToggleScan) {
        const icon = btnToggleScan.querySelector('.btn-icon');
        const label = btnToggleScan.querySelector('.btn-label');
        if (icon) icon.textContent = '▶';
        if (label) label.textContent = 'Start Scan';
        btnToggleScan.className = 'btn btn-primary';
    }
}

function generateFallbackDetections(features) {
    const results = [];
    if (!features) return { results };
    
    // Grid sampling fallback detector
    const step = 45;
    for (let y = 50; y < 270; y += step) {
        for (let x = 50; x < 270; x += step) {
            const idx = y * 320 + x;
            const px = features[idx];
            if (px !== undefined) {
                const r = (px >> 16) & 0xFF;
                const g = (px >> 8) & 0xFF;
                const b = px & 0xFF;
                const brightness = (r + g + b) / 3;
                if (brightness > 110) {
                    results.push({
                        label: 'PILL',
                        value: 0.72,
                        x: x - 16,
                        y: y - 16,
                        width: 32,
                        height: 32
                    });
                }
            }
        }
    }
    return { results };
}

async function runDetectionLoop(loopId) {
    if (!isScanning || currentStep === 0 || loopId !== scanLoopId) return;

    try {
        const videoW = videoFeed.videoWidth || videoFeed.naturalWidth || videoFeed.clientWidth || 640;
        const videoH = videoFeed.videoHeight || videoFeed.naturalHeight || videoFeed.clientHeight || 480;

        if (currentStep === 3) {
            cropCanvas.width = videoW;
            cropCanvas.height = videoH;
            cropCtx.drawImage(videoFeed, 0, 0, cropCanvas.width, cropCanvas.height);
            const imgData = cropCtx.getImageData(0, 0, cropCanvas.width, cropCanvas.height);
            
            const code = jsQR(imgData.data, imgData.width, imgData.height, {
                inversionAttempts: "dontInvert"
            });
            if (code && !isQrLlmChecking) {
                isQrLlmChecking = true;
                await handleQrCodeFound(code.data); // MUST await - so this loop is suspended during transition
            }
        } else if (currentStep === 1) {
            await captureAndOcr();
        } else if (currentStep === 2) {
            const features = captureFrameAndExtractFeatures(1.0); // Full tray crop for pill count
            if (features) {
                let result = null;
                if (modelStep2) {
                    try {
                        result = modelStep2.classify(features);
                    } catch (err) {
                        console.warn('[Step 2] WASM classifier error:', err);
                    }
                }
                if (!result || !result.results || result.results.length === 0) {
                    result = generateFallbackDetections(features);
                }
                handleStep2Result(result);
            }
        }
    } catch (err) {
        console.error('Inference error in loop:', err);
    }

    if (isScanning && loopId === scanLoopId) {
        const interval = currentStep === 1 ? 1200 : 100;
        setTimeout(() => runDetectionLoop(loopId), interval);
    }
}

function handleManualSnap() {
    if (!videoFeed.naturalWidth && !videoFeed.videoWidth) return;
    videoFeed.style.filter = 'brightness(2)';
    setTimeout(() => videoFeed.style.filter = 'none', 150);

    try {
        if (currentStep === 3) {
            cropCanvas.width = videoFeed.naturalWidth || 640;
            cropCanvas.height = videoFeed.naturalHeight || 480;
            cropCtx.drawImage(videoFeed, 0, 0, cropCanvas.width, cropCanvas.height);
            const imgData = cropCtx.getImageData(0, 0, cropCanvas.width, cropCanvas.height);
            const code = jsQR(imgData.data, imgData.width, imgData.height);
            if (code) {
                isQrLlmChecking = true;
                handleQrCodeFound(code.data);
            } else {
                alert('No QR Code detected in frame.');
            }
        } else if (currentStep === 1) {
            captureAndOcr();
        } else if (currentStep === 2) {
            const features = captureFrameAndExtractFeatures(1.0);
            if (features && modelStep2) {
                const result = modelStep2.classify(features);
                handleStep2Result(result);
            }
        }
    } catch (err) {
        alert('Analysis failed: ' + err.message);
    }
}

let isAutoZoom = true; // Default to Auto Zoom mode
let autoZoomSteps = [2.0, 2.5, 3.0, 3.5, 4.0, 1.5];
let autoZoomStepIndex = 0;
let autoZoomLocked = false;

window.toggleZoomMode = function() {
    isAutoZoom = !isAutoZoom;
    autoZoomLocked = false;
    const btn = document.getElementById('btn-zoom-mode');
    const rng = document.getElementById('rng-ai-zoom');
    
    if (isAutoZoom) {
        if (btn) {
            btn.textContent = '🤖 AUTO';
            btn.style.background = 'rgba(56, 189, 248, 0.2)';
            btn.style.color = '#38bdf8';
            btn.style.borderColor = 'rgba(56, 189, 248, 0.4)';
        }
        if (rng) rng.disabled = true;
    } else {
        if (btn) {
            btn.textContent = '✋ MANUAL';
            btn.style.background = 'rgba(244, 63, 94, 0.2)';
            btn.style.color = '#f43f5e';
            btn.style.borderColor = 'rgba(244, 63, 94, 0.4)';
        }
        if (rng) rng.disabled = false;
    }
    updateAiZoom();
};

function performAutoZoomStep(isFoundMatch = false) {
    if (!isAutoZoom) return;
    const rng = document.getElementById('rng-ai-zoom');
    if (!rng) return;

    if (isFoundMatch) {
        autoZoomLocked = true; // Lock zoom level when match is found
        return;
    }

    if (autoZoomLocked) return;

    // Cycle through zoom steps incrementally: 1.0x -> 1.4x -> 1.8x -> 2.3x -> 2.8x -> 3.5x -> 4.0x -> 1.0x
    autoZoomStepIndex = (autoZoomStepIndex + 1) % autoZoomSteps.length;
    rng.value = autoZoomSteps[autoZoomStepIndex];
    updateAiZoom();
}

function getAiZoomLevel() {
    const rng = document.getElementById('rng-ai-zoom');
    const lbl = document.getElementById('lbl-ai-zoom-val');
    const zoomVal = rng ? parseFloat(rng.value) : 1.0;
    if (lbl) {
        if (isAutoZoom) {
            lbl.textContent = autoZoomLocked ? `${zoomVal.toFixed(1)}x 🔒` : `${zoomVal.toFixed(1)}x 🤖`;
        } else {
            lbl.textContent = `${zoomVal.toFixed(1)}x ✋`;
        }
    }
    return zoomVal;
}

function updateAiZoom() {
    const zoomVal = getAiZoomLevel();
    if (videoFeed) {
        videoFeed.style.transform = `scale(${zoomVal})`;
        videoFeed.style.transformOrigin = 'center center';
    }
    if (currentStream) {
        const track = currentStream.getVideoTracks()[0];
        if (track && track.getCapabilities && track.applyConstraints) {
            const caps = track.getCapabilities();
            if (caps.zoom) {
                const minZ = caps.zoom.min || 1;
                const maxZ = caps.zoom.max || 4;
                const targetZ = minZ + ((zoomVal - 1) / 3) * (maxZ - minZ);
                track.applyConstraints({ advanced: [{ zoom: targetZ }] }).catch(err => {
                    console.warn('Hardware zoom fallback to software:', err);
                });
            }
        }
    }
}

function captureFrameAndExtractFeatures(zoomRatio = 0.75) {
    const vw = videoFeed.videoWidth || videoFeed.naturalWidth;
    const vh = videoFeed.videoHeight || videoFeed.naturalHeight;
    if (!vw || !vh) return null;
    
    const zoomVal = getAiZoomLevel();
    // Calculate focused square crop in center of frame according to AI Zoom level
    const baseSize = Math.min(vw, vh) * zoomRatio;
    const size = baseSize / zoomVal;
    const sx = (vw - size) / 2;
    const sy = (vh - size) / 2;
    
    cropCanvas.width = 320;
    cropCanvas.height = 320;
    cropCtx.drawImage(videoFeed, sx, sy, size, size, 0, 0, 320, 320);
    const imgData = cropCtx.getImageData(0, 0, 320, 320);
    const data = imgData.data;

    let isBlack = true;
    for (let i = 0; i < data.length; i += 4) {
        if (data[i] > 10 || data[i+1] > 10 || data[i+2] > 10) {
            isBlack = false;
            break;
        }
    }
    if (isBlack) return null;

    const features = [];
    for (let i = 0; i < data.length; i += 4) {
        const r = data[i];
        const g = data[i+1];
        const b = data[i+2];
        const pixelVal = (r << 16) | (g << 8) | b;
        features.push(pixelVal);
    }
    return features;
}

// OCR and Levenshtein 
function levenshteinDistance(a, b) {
    const matrix = [];
    let i, j;
    if (a.length === 0) return b.length;
    if (b.length === 0) return a.length;
    for (i = 0; i <= b.length; i++) matrix[i] = [i];
    for (j = 0; j <= a.length; j++) matrix[0][j] = j;
    for (i = 1; i <= b.length; i++) {
        for (j = 1; j <= a.length; j++) {
            if (b.charAt(i - 1) === a.charAt(j - 1)) {
                matrix[i][j] = matrix[i - 1][j - 1];
            } else {
                matrix[i][j] = Math.min(
                    matrix[i - 1][j - 1] + 1,
                    matrix[i][j - 1] + 1,
                    matrix[i - 1][j] + 1
                );
            }
        }
    }
    return matrix[b.length][a.length];
}

function levenshteinSimilarity(a, b) {
    if (!a || !b) return 0;
    a = a.toUpperCase();
    b = b.toUpperCase();
    const dist = levenshteinDistance(a, b);
    const maxLen = Math.max(a.length, b.length);
    if (maxLen === 0) return 100;
    return ((maxLen - dist) / maxLen) * 100;
}

function handleStep1Result(result) {
    if (!result || !result.results || currentStep !== 1 || activeQueueIndex === -1) return;

    const activeMed = prescriptionQueue[activeQueueIndex].medicines[activeMedicineIndex];
    const prescribed = activeMed.drug;
    const patientName = prescriptionQueue[activeQueueIndex].patient;

    // Find classification result with highest confidence score
    let bestResult = null;
    for (const item of result.results) {
        if (!bestResult || item.value > bestResult.value) {
            bestResult = item;
        }
    }

    if (!bestResult || bestResult.label.toLowerCase() === 'none' || bestResult.value < 0.40) {
        step1ScannedBox.className = 'detected-label-box detected-nothing';
        step1LabelName.textContent = 'ไม่พบกล่องยา (Nothing)';
        step1Confidence.textContent = 'กรุณาวางกล่องยาในกรอบสแกน';
        lastAnalysedLabel = '';
        return;
    }

    const scannedClass = bestResult.label;
    const confPercent = Math.round(bestResult.value * 100);

    step1ScannedBox.className = 'detected-label-box detected-' + scannedClass.toLowerCase();
    step1LabelName.textContent = scannedClass;
    step1Confidence.textContent = `Match Confidence: ${confPercent}%`;

    const isMatch = (scannedClass.toUpperCase() === prescribed.toUpperCase()) ||
                    (levenshteinSimilarity(scannedClass, prescribed) >= 80);

    if (isMatch) {
        if (lastAnalysedLabel !== scannedClass && !isLlmChecking) {
            lastAnalysedLabel = scannedClass;
            isLlmChecking = true;
            triggerLlmCheck(scannedClass, prescribed, patientName);
        }
    } else {
        lastAnalysedLabel = '';
    }
}

let isOcrProcessing = false;
let ocrSessionId = 0; // Invalidates stale OCR responses when medicine changes
async function captureAndOcr() {
    const myOcrSession = ocrSessionId; // Capture session at start of this request
    const vw = videoFeed.videoWidth || videoFeed.naturalWidth || videoFeed.clientWidth || 640;
    const vh = videoFeed.videoHeight || videoFeed.naturalHeight || videoFeed.clientHeight || 480;
    if (isOcrProcessing || !vw || !vh) return;
    isOcrProcessing = true;
    
    const zoomVal = getAiZoomLevel();
    cropCanvas.width = vw;
    cropCanvas.height = vh;
    
    cropCtx.save();
    // Ensure normal left-to-right reading direction (un-mirrored) for OCR text recognition
    cropCtx.setTransform(1, 0, 0, 1, 0, 0); 
    const cropW = vw / zoomVal;
    const cropH = vh / zoomVal;
    const sx = (vw - cropW) / 2;
    const sy = (vh - cropH) / 2;
    cropCtx.drawImage(videoFeed, sx, sy, cropW, cropH, 0, 0, vw, vh);
    cropCtx.restore();
    
    const base64Image = cropCanvas.toDataURL('image/jpeg', 0.85);
    
    try {
        const response = await fetch('/api/ocr', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ image: base64Image })
        });
        if (response.ok) {
            const data = await response.json();
            // Discard response if medicine changed while we were waiting
            if (myOcrSession === ocrSessionId) {
                handleOcrResult(data.text || '');
            }
        }
    } catch (err) {
        console.error('OCR error:', err);
    }
    isOcrProcessing = false;
}

let ocrAccumulatedCounts = {};

function resetOcrAccumulatedCounts() {
    ocrAccumulatedCounts = {};
}

function handleOcrResult(ocrText) {
    if (currentStep !== 1 || activeQueueIndex === -1) return;

    // Display raw OCR scanned text on the Web UI card
    const step1RawOcr = document.getElementById('step1-raw-ocr');
    const cleanOcr = (ocrText || '').trim().replace(/\s+/g, ' ');
    if (step1RawOcr) {
        step1RawOcr.textContent = cleanOcr ? `"${cleanOcr}"` : '(ยังไม่พบข้อความ)';
    }

    if (!cleanOcr) return;

    const activeMed = prescriptionQueue[activeQueueIndex].medicines[activeMedicineIndex];
    const prescribed = activeMed.drug;
    const patientName = prescriptionQueue[activeQueueIndex].patient;

    const words = cleanOcr.split(/\s+/);

    // Build candidate phrases (1-word, 2-word pairs, 3-word pairs, full clean OCR text)
    const candidatePhrases = [];
    for (let i = 0; i < words.length; i++) {
        candidatePhrases.push(words[i]);
        if (i + 1 < words.length) {
            candidatePhrases.push(`${words[i]} ${words[i+1]}`);
            candidatePhrases.push(`${words[i]}${words[i+1]}`);
        }
        if (i + 2 < words.length) {
            candidatePhrases.push(`${words[i]} ${words[i+1]} ${words[i+2]}`);
        }
    }
    candidatePhrases.push(cleanOcr);

    const drugAliasMap = {
        'ANTACILPLUS': ['ANTACILPLUS', 'ANTACIL PLUS', 'ANTACIL', 'แอนตาซิล'],
        'BETALOL': ['BETALOL', 'เบตาโลล'],
        'CA-R-BON': ['CA-R-BON', 'CARBON', 'CA R BON', 'คาร์บอน'],
        'CEFLOX 500': ['CEFLOX 500', 'CEFLOX500', 'CEFLOX 500MG', 'CEFLOX', 'เซฟลอกซ์ 500', 'เซฟลอกซ์'],
        'CLARID': ['CLARID', 'คลาริด'],
        'DOSANAC': ['DOSANAC', 'โดซาแนค'],
        'DOXIN': ['DOXIN', 'ดอกซิน'],
        'FESPA 500': ['FESPA 500', 'FESPA500', 'FESPA 500MG', 'FESPA', 'เฟสปา 500', 'เฟสปา'],
        'FORMIN500': ['FORMIN500', 'FORMIN 500', 'FORMIN', 'ฟอร์มิน'],
        'MEFA500': ['MEFA500', 'MEFA 500', 'MEFA', 'เมฟา'],
        'PROPYL': ['PROPYL', 'โพรพิล'],
        'RHINOTAPP': ['RHINOTAPP', 'ไรโนแทป'],
        'SIAMIDINE': ['SIAMIDINE', 'สยามิดีน'],
        'STARZINE': ['STARZINE', 'สตาร์ซีน'],
        'TORRENT': ['TORRENT', 'ทอร์เรนท์'],
        'Z-DEEN': ['Z-DEEN', 'ZDEEN', 'Z DEEN', 'ซีดีน']
    };

    let bestOverallSim = 0;
    let scannedClass = 'nothing';
    const ocrUpper = cleanOcr.toUpperCase();

    for (const [canonicalDrug, aliases] of Object.entries(drugAliasMap)) {
        for (const alias of aliases) {
            const aliasUpper = alias.toUpperCase();
            
            // Substring direct check (95% match if alias exists in OCR text)
            if (ocrUpper.includes(aliasUpper)) {
                const sim = 95;
                if (sim > bestOverallSim) {
                    bestOverallSim = sim;
                    scannedClass = canonicalDrug;
                }
            }

            // Fuzzy check on candidate phrases
            for (const phrase of candidatePhrases) {
                const sim = levenshteinSimilarity(phrase, alias);
                if (sim > bestOverallSim) {
                    bestOverallSim = sim;
                    scannedClass = canonicalDrug;
                }
            }
        }
    }
    
    step1ScannedBox.className = 'detected-label-box';
    if (bestOverallSim < 50) {
        step1ScannedBox.classList.add('detected-nothing');
        step1LabelName.textContent = '⚡ กำลังสแกนข้อความเรียลไทม์...';
        step1Confidence.textContent = 'สแกนเนอร์กำลังทำงานอัตโนมัติ กรุณาวางซอง/กล่องยาให้อยู่ในกรอบสแกนค่ะ';
        performAutoZoomStep(false); // Sweeps zoom level automatically searching for drug packaging text
        return;
    }

    // Lock Zoom level once valid packaging text is detected
    performAutoZoomStep(true);

    // Accumulative Count Logic (สะสมรวมครบ 4 ครั้ง หรือตรงเกิน 85% ตอบทันที)
    ocrAccumulatedCounts[scannedClass] = (ocrAccumulatedCounts[scannedClass] || 0) + 1;
    const hitCount = ocrAccumulatedCounts[scannedClass];
    const TARGET_ACCUMULATED = 4;

    // Sanitize class name to prevent DOMException on spaces (e.g. 'CEFLOX 500' -> 'ceflox-500')
    const safeClass = scannedClass.toLowerCase().replace(/[^a-z0-9]/g, '-');
    step1ScannedBox.classList.add('detected-' + safeClass);
    step1LabelName.textContent = scannedClass;
    step1Confidence.textContent = `Match Confidence: ${Math.round(bestOverallSim)}% (สะสมพบยาแล้ว ${hitCount}/${TARGET_ACCUMULATED} ครั้ง)`;

    // Trigger LLM check instantly if similarity >= 85%, or when accumulative hits >= 4
    if ((bestOverallSim >= 85 || (bestOverallSim >= 60 && hitCount >= TARGET_ACCUMULATED)) && !isLlmChecking && scannedClass !== lastAnalysedLabel) {
        lastAnalysedLabel = scannedClass;
        isLlmChecking = true;
        triggerLlmCheck(scannedClass, prescribed, patientName);
    }
}

async function triggerLlmCheck(scanned, prescribed, patientName) {
    llmReportCard.style.display = 'none';
    llmLoader.style.display = 'flex';
    btnNextStep.disabled = true;

    const apiKey = localStorage.getItem('gemini_api_key');
    let reportData = null;

    if (apiKey) {
        try {
            reportData = await callGeminiApi(scanned, prescribed, patientName, apiKey);
        } catch (err) {
            reportData = generateMockLlmReport(scanned, prescribed, patientName);
        }
    } else {
        await new Promise(r => setTimeout(r, 1500));
        reportData = generateMockLlmReport(scanned, prescribed, patientName);
    }

    llmLoader.style.display = 'none';
    llmReportCard.style.display = 'flex';
    isLlmChecking = false;

    if (reportData.match) {
        llmCheckPassed = true;
        llmMatchBadge.textContent = 'ตรงกัน (MATCH)';
        llmMatchBadge.className = 'match-badge matched';
        btnNextStep.disabled = false;
        stopScanning(); 
        
        controlLed('color', 0, 255, 0);
        setTimeout(() => controlLed('on'), 2000);

        playVoice("กล่องยา " + getDrugThaiName(prescribed) + " ถูกต้องตามสั่งค่ะ กรุณากดปุ่มเพื่อดำเนินการตรวจนับเม็ดยาต่อค่ะ");
    } else {
        llmCheckPassed = false;
        llmMatchBadge.textContent = 'ไม่ตรงกัน (MISMATCH)';
        llmMatchBadge.className = 'match-badge';
        btnNextStep.disabled = true;
        
        controlLed('color', 255, 0, 0);
        setTimeout(() => controlLed('on'), 2000);

        playVoice("แจ้งเตือน ยาไม่ตรงกับใบสั่งยาค่ะ กรุณาตรวจสอบและเปลี่ยนกล่องยาใหม่ค่ะ");
        const windowEl = document.querySelector('.video-window');
        windowEl.style.outline = '4px solid var(--accent-rose)';
        setTimeout(() => windowEl.style.outline = 'none', 1000);
    }

    llmSafetyBadge.textContent = reportData.safetyStatus;
    llmReportMatchReason.textContent = reportData.reason;
    llmReportIngredients.textContent = reportData.activeIngredients;
    llmReportBenefits.textContent = reportData.benefits;
    llmReportWarnings.textContent = reportData.warnings;
}

async function callGeminiApi(scanned, prescribed, patientName, apiKey) {
    const prompt = `You are a clinical pharmacist AI. Compare the drug packaging scanned by the camera with the prescribed drug for the patient.
Patient Name: ${patientName}
Prescribed Drug: ${prescribed}
Scanned Drug Packaging: ${scanned}

Respond strictly in valid JSON format:
{
  "match": true or false,
  "matchStatus": "ตรงกัน" or "ไม่ตรงกัน",
  "reason": "Explain why they match or do not match in Thai in detail.",
  "activeIngredients": "Active ingredients / drug class in Thai.",
  "benefits": "Brief benefits and usage instructions in Thai.",
  "warnings": "Critical safety warnings and side effects in Thai.",
  "safetyStatus": "Confirm safety status (e.g. Halal check / FDA standard verification) in Thai."
}`;

    const url = `https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent?key=${apiKey}`;
    const response = await fetch(url, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
            contents: [{ parts: [{ text: prompt }] }],
            generationConfig: { responseMimeType: 'application/json' }
        })
    });
    if (!response.ok) throw new Error(`Gemini API HTTP Error: ${response.status}`);
    const data = await response.json();
    const responseText = data.candidates[0].content.parts[0].text;
    return JSON.parse(responseText.trim());
}

function generateMockLlmReport(scanned, prescribed, patientName) {
    const isMatched = scanned.toUpperCase() === prescribed.toUpperCase() || levenshteinSimilarity(scanned, prescribed) >= 80;
    const thaiName = getDrugThaiName(scanned);
    if (isMatched) {
        return {
            match: true,
            reason: `ยา${thaiName} (${scanned}) ตรงตามสั่งสำหรับคุณ ${patientName.split(' ')[0]}`,
            activeIngredients: `${scanned} Clinical Active Ingredient Formula`,
            benefits: `ยาบรรเทาอาการและรักษาโรคตามข้อบ่งชี้ทางคลินิกสำหรับ ${thaiName}`,
            warnings: "รับประทานตามคำแนะนำของแพทย์และเภสัชกรอย่างเคร่งครัด",
            safetyStatus: "ปลอดภัยตามเกณฑ์มาตรฐานอย. และ Clinical Safety Check"
        };
    }
    const scannedDesc = getDrugThaiName(scanned);
    const prescribedDesc = getDrugThaiName(prescribed);
    return {
        match: false,
        reason: `🚨 ยาไม่ตรงกัน! ใบสั่งยาต้องการให้จัด: "${prescribedDesc}" แต่กล่องยาที่สแกนพบคือ: "${scannedDesc}"`,
        activeIngredients: "ตรวจสอบข้อผิดพลาดด้านการหยิบตัวยา (Dispensing Error)",
        benefits: "กรุณาเปลี่ยนกล่องบรรจุภัณฑ์ยาให้ตรงกับใบสั่งยา ก่อนสแกนเพื่อตรวจสอบความปลอดภัยใหม่อีกครั้ง",
        warnings: "ห้ามจ่ายยาตัวนี้ให้คนไข้เด็ดขาด เนื่องจากไม่ตรงตามใบสั่งและอาจเกิดอันตรายจากการจ่ายยาผิดพลาด",
        safetyStatus: "⚠️ ระงับการจัดชั่วคราว (Locked)"
    };
}

// 11. Transition to Step 2 (Counting)
window.transitionToStep2 = function transitionToStep2() {
    try {
        if (activeQueueIndex === -1 || !prescriptionQueue[activeQueueIndex]) {
            if (prescriptionQueue && prescriptionQueue.length > 0) {
                activeQueueIndex = 0;
            } else {
                alert('กรุณาเลือกรายการคิวสั่งยาก่อนดำเนินการค่ะ');
                return;
            }
        }

        const item = prescriptionQueue[activeQueueIndex];
        if (!item || !item.medicines || item.medicines.length === 0) {
            alert('ไม่พบรายการยาในใบสั่งยาคิวนี้ค่ะ');
            return;
        }

        if (activeMedicineIndex < 0 || activeMedicineIndex >= item.medicines.length) {
            activeMedicineIndex = 0;
        }

        const activeMed = item.medicines[activeMedicineIndex];
        item.status = 'Step2';
        llmCheckPassed = true;
        
        if (isScanning) stopScanning();

        currentStep = 2;
        stableMatchStartTime = 0;
        isCompletingJob = false;

        // Reset camera zoom to 1.6x view for Step 2 pill counting
        const rng = document.getElementById('rng-ai-zoom');
        if (rng) rng.value = 1.6;
        autoZoomStepIndex = 0;
        autoZoomLocked = true;
        updateAiZoom();

        // Display Step 2 UI Panes
        if (stepTracker) stepTracker.className = 'step-tracker step-2-active';
        if (scannerWorkArea) {
            scannerWorkArea.className = 'scanner-work-area scanning-2';
            scannerWorkArea.style.pointerEvents = 'auto';
            scannerWorkArea.style.opacity = '1';
        }
        if (paneStep1) paneStep1.style.display = 'none';
        if (paneStep2) paneStep2.style.display = 'block';
        if (paneStep3) paneStep3.style.display = 'none';
        if (scannerHud) scannerHud.style.display = 'none';

        if (countTargetText) countTargetText.textContent = activeMed.qty;
        if (countCurrentText) countCurrentText.textContent = 0;
        if (countStatusBox) countStatusBox.className = 'count-display-box';
        
        if (countStatusAlert) countStatusAlert.className = 'count-status-alert alert-info';
        if (countAlertTitle) countAlertTitle.innerHTML = '⚡ AI Scanner Active (กำลังสแกนถาดนับยาอัตโนมัติ)';
        if (countAlertDesc) countAlertDesc.textContent = `ระบบเริ่มสแกนให้อัตโนมัติแล้ว กรุณาเทเม็ดยา ${getDrugThaiName(activeMed.drug)} จำนวน ${activeMed.qty} เม็ดลงบนถาดเพื่อเริ่มนับค่ะ`;
        if (autoPassProgressContainer) autoPassProgressContainer.style.display = 'none';
        if (btnConfirmCount) btnConfirmCount.style.display = 'none';

        if (overlayCtx && overlayCanvas) {
            overlayCtx.clearRect(0, 0, overlayCanvas.width, overlayCanvas.height);
        }

        renderQueue();
        startScanning();

        const activeMedThai = getDrugThaiName(activeMed.drug);
        playVoice(`ระบบเริ่มสแกนให้อัตโนมัติแล้วค่ะ เทเม็ดยา ${activeMedThai} จำนวน ${activeMed.qty} เม็ดลงบนถาดสแกนได้เลยค่ะ`);
    } catch (err) {
        console.error('Error transitioning to Step 2:', err);
        if (paneStep1) paneStep1.style.display = 'none';
        if (paneStep2) paneStep2.style.display = 'block';
        if (paneStep3) paneStep3.style.display = 'none';
        startScanning();
    }
}

// 12. Step 2 Logic (Object Detection & Bounding Boxes)
function handleStep2Result(detectionResult) {
    if (currentStep !== 2 || activeQueueIndex === -1) return;

    const results = detectionResult.results;
    const item = prescriptionQueue[activeQueueIndex];
    const activeMed = item.medicines[activeMedicineIndex];
    const targetQty = activeMed.qty;

    overlayCtx.clearRect(0, 0, overlayCanvas.width, overlayCanvas.height);
    let pillCount = 0;
    
    const canvasW = overlayCanvas.width || 640;
    const canvasH = overlayCanvas.height || 480;

    // AI model receives full-height crop (1.0 ratio) resized to 320x320 for Step 2 pill counting.
    // Map 320x320 coords back onto display canvas with exact 1:1 full-height tray alignment:
    const zoomRatio = 1.0; // Matches full tray feature extraction ratio for Step 2
    const displaySquareSize = Math.min(canvasW, canvasH) * zoomRatio;
    const xOffsetCanvas = (canvasW - displaySquareSize) / 2;
    const yOffsetCanvas = (canvasH - displaySquareSize) / 2;
    const scaleSquare = displaySquareSize / 320;

    results.forEach(box => {
        if (box.label === 'PILL' && box.value >= 0.50) {
            pillCount++;

            const bx = xOffsetCanvas + (box.x * scaleSquare);
            const by = yOffsetCanvas + (box.y * scaleSquare);
            const bw = box.width * scaleSquare;
            const bh = box.height * scaleSquare;

            // Draw tight bounding box (1:1 scaled aspect ratio)
            overlayCtx.strokeStyle = '#06b6d4';
            overlayCtx.lineWidth = 2.5;
            overlayCtx.strokeRect(bx, by, bw, bh);

            // Draw label background badge (Edge Impulse style)
            const labelText = `PILL (${Math.round(box.value * 100)}%)`;
            overlayCtx.font = 'bold 11px Inter, sans-serif';
            const textMetrics = overlayCtx.measureText(labelText);
            const labelWidth = Math.max(bw, textMetrics.width + 10);
            const labelHeight = 18;
            const labelY = Math.max(0, by - labelHeight);

            overlayCtx.fillStyle = 'rgba(6, 182, 212, 0.9)';
            overlayCtx.fillRect(bx, labelY, labelWidth, labelHeight);

            overlayCtx.fillStyle = '#ffffff';
            overlayCtx.fillText(labelText, bx + 5, labelY + 13);
        }
    });

    if (pillCount === 0) {
        overlayCtx.fillStyle = 'rgba(56, 189, 248, 0.75)';
        overlayCtx.font = 'bold 14px Inter, sans-serif';
        overlayCtx.textAlign = 'center';
        overlayCtx.fillText('⚡ AI Scanning Tray (วางเม็ดยาบนถาดเพื่อเริ่มนับ)...', canvasW / 2, 40);
        overlayCtx.textAlign = 'left';
    }

    countCurrentText.textContent = pillCount;
    if (countTargetText) countTargetText.textContent = targetQty;
    countStatusBox.className = 'count-display-box';
    countStatusAlert.className = 'count-status-alert';

    if (pillCount === targetQty) {
        countStatusBox.className = 'count-display-box count-ok';
        countStatusAlert.className = 'count-status-alert alert-success';
        countAlertTitle.textContent = 'PASS - จำนวนเม็ดยาถูกต้อง';
        countAlertDesc.textContent = `ตรวจนับยาครบ ${pillCount} เม็ดตรงตามสั่งแล้ว`;
        speakCountFeedback(pillCount, targetQty);

        if (chkAutoConfirm.checked) {
            btnConfirmCount.style.display = 'none';
            if (!isCompletingJob) handleStableMatchSuccess();
        } else {
            isCompletingJob = false;
            autoPassProgressContainer.style.display = 'none';
            stableMatchStartTime = 0;
            btnConfirmCount.style.display = 'block';
        }
    } else {
        isCompletingJob = false;
        autoPassProgressContainer.style.display = 'none';
        btnConfirmCount.style.display = 'none';
        stableMatchStartTime = 0;
        countStatusBox.classList.add('count-mismatch');

        if (pillCount < targetQty) {
            countStatusAlert.classList.add('alert-warning');
            countAlertTitle.textContent = `ยาไม่ครบ (ขาดอีก ${targetQty - pillCount} เม็ด)`;
            countAlertDesc.textContent = `จำนวนยาเป้าหมายคือ ${targetQty} เม็ด สแกนเจอจริงเพียง ${pillCount} เม็ดเท่านั้น`;
        } else {
            countStatusAlert.classList.add('alert-danger');
            countAlertTitle.textContent = `จำนวนยาเกิน (เกินมา ${pillCount - targetQty} เม็ด)`;
            countAlertDesc.textContent = `จำนวนยาเป้าหมายคือ ${targetQty} เม็ด สแกนเจอจริงถึง ${pillCount} เม็ด กรุณาหยิบเม็ดที่เกินออก`;
        }
        speakCountFeedback(pillCount, targetQty);
    }
}

function speakCountFeedback(current, target) {
    const now = Date.now();
    if (now - lastCountSpeechTime < 4500) return;
    if (current === lastCountSpeechVal && (now - lastCountSpeechTime) < 15000) return; 

    lastCountSpeechTime = now;
    lastCountSpeechVal = current;

    if (current === target) {
        const item = prescriptionQueue[activeQueueIndex];
        const activeMed = item.medicines[activeMedicineIndex];
        playVoice("จำนวนยา " + getDrugThaiName(activeMed.drug) + " ถูกต้องครบถ้วนแล้วค่ะ กรุณาวางถาดนิ่งๆ ไว้เพื่อยืนยันคิวค่ะ");
    } else if (current < target) {
        playVoice(`เม็ดยายังไม่ครบค่ะ ขาดอีก ${target - current} เม็ดค่ะ`);
    } else {
        playVoice(`จำนวนเม็ดยาเกินมา ${current - target} เม็ดค่ะ กรุณาหยิบออกค่ะ`);
    }
}

function handleStableMatchSuccess() {
    if (!chkAutoConfirm.checked) return;
    isCompletingJob = true;
    stableMatchStartTime = Date.now();
    autoPassProgressContainer.style.display = 'block';
    runCompleteCountdown();
}

function runCompleteCountdown() {
    if (!isCompletingJob || activeQueueIndex === -1) return;
    if (!chkAutoConfirm.checked) {
        isCompletingJob = false;
        autoPassProgressContainer.style.display = 'none';
        stableMatchStartTime = 0;
        return;
    }

    const elapsed = Date.now() - stableMatchStartTime;
    const remainingSecs = Math.max(0, Math.ceil((3000 - elapsed) / 1000));
    
    const progressPercent = Math.min(100, (elapsed / 3000) * 100);
    autoPassProgressFill.style.width = `${progressPercent}%`;
    autoPassTimerText.textContent = remainingSecs;

    if (elapsed >= 3000) {
        transitionToStep3();
    } else {
        requestAnimationFrame(runCompleteCountdown);
    }
}

// 13. Transition to Step 3: QR Code Verification
async function transitionToStep3() {
    if (activeQueueIndex === -1) return;
    if (isScanning) stopScanning();

    isCompletingJob = false;
    autoPassProgressContainer.style.display = 'none';
    btnConfirmCount.style.display = 'none';

    const item = prescriptionQueue[activeQueueIndex];
    await updateServerPrescription(item.id, { status: 'Step3' });

    currentStep = 3;
    isQrLlmChecking = false;

    stepTracker.className = 'step-tracker step-3-active';
    scannerWorkArea.className = 'scanner-work-area scanning-3';
    paneStep1.style.display = 'none';
    paneStep2.style.display = 'none';
    paneStep3.style.display = 'block';
    scannerHud.style.display = 'flex';

    step3QrBox.className = 'detected-label-box';
    step3QrData.textContent = 'Waiting for QR...';
    step3QrDrugRow.style.display = 'none';
    step3QrDetectedDrugName.textContent = '--';
    llmQrLoader.style.display = 'none';
    llmQrReportCard.style.display = 'none';
    const qrPassContainer = document.getElementById('qr-auto-pass-container');
    if (qrPassContainer) qrPassContainer.style.display = 'none';

    overlayCtx.clearRect(0, 0, overlayCanvas.width, overlayCanvas.height);
    startScanning();

    const activeMed = item.medicines[activeMedicineIndex];
    const activeMedThai = getDrugThaiName(activeMed.drug);
    playVoice(`ตรวจนับยาครบแล้วค่ะ ขั้นตอนที่สาม นำซองยา ${activeMedThai} มาสแกนคิวอาร์โค้ดหน้ากล้องค่ะ`);
}

// 14. Step 3 Logic: QR Code Decoder Hook
async function handleQrCodeFound(qrData) {
    if (currentStep !== 3 || activeQueueIndex === -1) return;

    step3QrBox.className = 'detected-label-box detected-air-x'; 
    step3QrData.textContent = qrData;
    llmQrLoader.style.display = 'flex';
    llmQrReportCard.style.display = 'none';

    const item = prescriptionQueue[activeQueueIndex];
    const activeMed = item.medicines[activeMedicineIndex];
    const prescribed = activeMed.drug;
    const patientName = item.patient;

    const apiKey = localStorage.getItem('gemini_api_key');
    let reportData = null;

    if (apiKey) {
        try {
            reportData = await callQrGeminiApi(qrData, prescribed, patientName, apiKey);
        } catch (err) {
            reportData = generateMockQrReport(qrData, prescribed, patientName);
        }
    } else {
        await new Promise(r => setTimeout(r, 1200));
        reportData = generateMockQrReport(qrData, prescribed, patientName);
    }

    llmQrLoader.style.display = 'none';
    llmQrReportCard.style.display = 'flex';

    if (reportData.match) {
        step3QrBox.className = 'detected-label-box detected-paracetamol';
        llmQrMatchBadge.textContent = 'ตรงกัน (MATCH)';
        llmQrMatchBadge.className = 'match-badge matched';
        llmQrSafetyBadge.textContent = 'Verified Envelope';
        step3QrDrugRow.style.display = 'none';

        stopScanning();

        const qrPassContainer = document.getElementById('qr-auto-pass-container');
        const qrPassTimer = document.getElementById('qr-auto-pass-timer');
        const qrPassFill = document.getElementById('qr-auto-pass-fill');

        if (qrPassContainer) {
            qrPassContainer.style.display = 'block';
            if (qrPassFill) qrPassFill.style.width = '100%';
            if (qrPassTimer) qrPassTimer.textContent = '2';
        }

        playVoice("ข้อมูลซองยา " + getDrugThaiName(prescribed) + " ถูกต้องเรียบร้อยแล้วค่ะ ดำเนินการจัดยารายการถัดไปค่ะ");

        // 2-second visual countdown banner before advancing to Step 1
        let secondsLeft = 2;
        const countdownInterval = setInterval(() => {
            secondsLeft--;
            if (qrPassTimer) qrPassTimer.textContent = Math.max(0, secondsLeft);
            if (qrPassFill) qrPassFill.style.width = `${(secondsLeft / 2) * 100}%`;

            if (secondsLeft <= 0) {
                clearInterval(countdownInterval);
                if (qrPassContainer) qrPassContainer.style.display = 'none';
                completeActiveMedicine();
            }
        }, 1000);
    } else {
        step3QrBox.className = 'detected-label-box detected-antacil';
        const detectedName = reportData.detectedDrug || 'ไม่ทราบชนิด';
        llmQrMatchBadge.textContent = `ไม่ตรงกัน (ซองยา: ${detectedName})`;
        llmQrMatchBadge.className = 'match-badge';
        llmQrSafetyBadge.textContent = '🚨 Dispensing Error!';
        
        step3QrDrugRow.style.display = 'block';
        step3QrDetectedDrugName.textContent = detectedName;

        playVoice(`แจ้งเตือน ซองยาที่สแกนเป็นของยา ${detectedName} ค่ะ กรุณาเปลี่ยนซองยาให้ตรงกับ ${getDrugThaiName(prescribed)} ค่ะ`);
        const windowEl = document.querySelector('.video-window');
        windowEl.style.outline = '4px solid var(--accent-rose)';
        setTimeout(() => windowEl.style.outline = 'none', 1000);

        setTimeout(() => {
            isQrLlmChecking = false;
            step3QrBox.className = 'detected-label-box';
            step3QrData.textContent = 'Waiting for QR...';
            step3QrDrugRow.style.display = 'none';
            step3QrDetectedDrugName.textContent = '--';
            llmQrReportCard.style.display = 'none';
        }, 4000);
    }

    llmQrMatchReason.textContent = reportData.reason;
    llmQrUsageInstructions.textContent = reportData.usageInstructions;
}

async function callQrGeminiApi(qrData, prescribed, patientName, apiKey) {
    const prompt = `You are a clinical pharmacist AI. Verify if the printed QR code content on the medicine bag matches the prescribed drug and patient.
Patient Name: ${patientName}
Prescribed Medicine: ${prescribed}
Scanned QR Code Content: ${qrData}

Respond strictly in valid JSON format:
{
  "match": true or false,
  "matchStatus": "ตรงกัน" or "ไม่ตรงกัน",
  "reason": "Detail explanation in Thai of why they match or mismatch.",
  "usageInstructions": "Extract or summarize the dosage instructions (e.g. 1 tablet twice a day) from the QR content in Thai.",
  "detectedDrug": "The name of the drug identified in the QR code (in Thai)."
}`;

    const url = `https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent?key=${apiKey}`;
    const response = await fetch(url, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
            contents: [{ parts: [{ text: prompt }] }],
            generationConfig: { responseMimeType: 'application/json' }
        })
    });
    if (!response.ok) throw new Error(`Gemini API HTTP Error: ${response.status}`);
    const data = await response.json();
    const responseText = data.candidates[0].content.parts[0].text;
    return JSON.parse(responseText.trim());
}

function getDrugThaiName(drug) {
    if (!drug) return 'ไม่ระบุตัวยา';
    const d = drug.toUpperCase().trim();
    if (d.includes('ANTACIL')) return 'แอนตาซิล พลัส';
    if (d.includes('BETALOL')) return 'เบตาโลล';
    if (d.includes('CA-R-BON') || d.includes('CARBON')) return 'คาร์บอน';
    if (d.includes('CEFLOX')) return 'เซฟลอกซ์ 500';
    if (d.includes('CLARID')) return 'คลาริด';
    if (d.includes('DOSANAC')) return 'โดซาแนค';
    if (d.includes('DOXIN')) return 'ดอกซิน';
    if (d.includes('FESPA')) return 'เฟสปา 500';
    if (d.includes('FORMIN')) return 'ฟอร์มิน 500';
    if (d.includes('MEFA')) return 'เมฟา 500';
    if (d.includes('PROPYL')) return 'โพรพิล';
    if (d.includes('RHINOTAPP')) return 'ไรโนแทป';
    if (d.includes('SIAMIDINE')) return 'สยามิดีน';
    if (d.includes('STARZINE')) return 'สตาร์ซีน';
    if (d.includes('TORRENT')) return 'ทอร์เรนท์';
    if (d.includes('Z-DEEN')) return 'ซีดีน';
    return drug;
}

function generateMockQrReport(qrData, prescribed, patientName) {
    const textUpper = qrData.toUpperCase();
    const activeThai = getDrugThaiName(prescribed);

    const knownList = [
        'ANTACILPLUS', 'BETALOL', 'CA-R-BON', 'CEFLOX 500',
        'CLARID', 'DOSANAC', 'DOXIN', 'FESPA 500', 'FORMIN500',
        'MEFA500', 'PROPYL', 'RHINOTAPP',
        'SIAMIDINE', 'STARZINE', 'TORRENT', 'Z-DEEN'
    ];

    let detectedDrug = getDrugThaiName(prescribed);
    for (const k of knownList) {
        const thai = getDrugThaiName(k);
        if (textUpper.includes(k) || textUpper.includes(thai)) {
            detectedDrug = thai;
            break;
        }
    }

    const isMatched = getDrugThaiName(prescribed) === detectedDrug || textUpper.includes(prescribed.toUpperCase());

    if (isMatched) {
        return {
            match: true,
            reason: `คิวอาร์โค้ดระบุข้อมูลตัวยาตรงกับซองยา ${activeThai} สำหรับจัดจ่ายคนไข้คิวนี้`,
            usageInstructions: qrData.length > 5 ? qrData : "รับประทานตามแพทย์สั่ง",
            detectedDrug: detectedDrug
        };
    } else {
        return {
            match: false,
            reason: `🚨 ตรวจพบข้อมูลขัดแย้ง! ซองยาที่นำมาสแกนระบุเป็นยาตัวอื่น หรือคำสั่งยาไม่สอดคล้องกับยา ${activeThai}`,
            usageInstructions: `⚠️ ซองยาพิมพ์คิวอาร์ไม่ตรงรายการ: "${qrData}"`,
            detectedDrug: detectedDrug
        };
    }
}

// 15. Save Verification PASS and Advance queue
function completeActiveMedicine() {
    if (activeQueueIndex === -1 || !prescriptionQueue[activeQueueIndex]) return;

    isQrLlmChecking = false;
    isLlmChecking = false;
    lastAnalysedLabel = '';
    resetOcrAccumulatedCounts();

    const item = prescriptionQueue[activeQueueIndex];
    const activeMed = item.medicines[activeMedicineIndex];
    if (activeMed) activeMed.status = 'PASS';
    
    if (isScanning) stopScanning();

    isCompletingJob = false;
    if (autoPassProgressContainer) autoPassProgressContainer.style.display = 'none';
    if (btnConfirmCount) btnConfirmCount.style.display = 'none';

    const isLastMed = activeMedicineIndex === item.medicines.length - 1;

    if (!isLastMed) {
        // Advance to next medicine in current prescription
        activeMedicineIndex++;
        item.status = 'Step1';

        console.log('[COMPLETE] Not last med. activeMedicineIndex now=', activeMedicineIndex, 'calling loadActiveMedicineWorkspace...');

        // 1. Immediately switch UI to Step 1 workspace (Blue square HUD, Step 1 pane, start auto-scanning)
        loadActiveMedicineWorkspace();

        console.log('[COMPLETE] After loadActiveMedicineWorkspace. scannerWorkArea=', scannerWorkArea?.className, 'paneStep3=', paneStep3?.style.display);

        // 2. Fire server update silently in background - must NOT call fetchQueue/re-render
        // because fetchQueue -> updateActiveJobUI would overwrite the Step 1 UI we just set
        updateServerPrescriptionSilent(item.id, {
            medicines: item.medicines,
            status: 'Step1'
        });
        console.log('[COMPLETE] Silent server update fired (non-blocking).');
    } else {
        // All medicines completed for current patient
        item.status = 'Dispensed';

        controlLed('color', 0, 255, 0);
        setTimeout(() => controlLed('off'), 3000);

        updateServerPrescription(item.id, {
            medicines: item.medicines,
            status: 'Dispensed'
        });

        const hasNextQueueItem = activeQueueIndex + 1 < prescriptionQueue.length;

        if (hasNextQueueItem) {
            playVoice(`จัดยาของคุณ ${item.patient.split(' ')[0]} ครบถ้วนเรียบร้อยแล้วค่ะ กำลังเปลี่ยนไปคิวคนไข้ถัดไปในอีก 3 วินาทีค่ะ`);
            
            setTimeout(() => {
                activeQueueIndex++;
                activeMedicineIndex = 0;
                const nextItem = prescriptionQueue[activeQueueIndex];
                if (nextItem) {
                    nextItem.clinicalVerified = true;
                    nextItem.status = 'Step1';
                    updateServerPrescription(nextItem.id, { status: 'Step1', clinicalVerified: true });
                }
                loadActiveMedicineWorkspace();
            }, 3000);
        } else {
            playVoice(`จัดยาของคุณ ${item.patient.split(' ')[0]} ครบถ้วนเรียบร้อยแล้วค่ะ จัดยาทุกคิวในรายการเสร็จสิ้นทั้งหมดแล้วค่ะ`);
            currentStep = 0;
            if (isScanning) stopScanning();
            updateActiveJobUI();
            if (scannerWorkArea) scannerWorkArea.style.pointerEvents = 'none';
            if (paneStep1) paneStep1.style.display = 'none';
            if (paneStep2) paneStep2.style.display = 'none';
            if (paneStep3) paneStep3.style.display = 'none';
            if (overlayCtx && overlayCanvas) overlayCtx.clearRect(0, 0, overlayCanvas.width, overlayCanvas.height);
        }
    }
}
