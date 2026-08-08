const express = require('express');
const path = require('path');
const app = express();
const PORT = process.env.PORT || 3000;

app.use(express.json({ limit: '50mb' }));
app.use(express.urlencoded({ limit: '50mb', extended: true }));

// Middleware to ensure correct MIME type for WebAssembly files
app.use((req, res, next) => {
    if (req.path.endsWith('.wasm')) {
        res.setHeader('Content-Type', 'application/wasm');
        // Add headers to allow SharedArrayBuffer if the model needs it (usually safe to add)
        res.setHeader('Cross-Origin-Opener-Policy', 'same-origin');
        res.setHeader('Cross-Origin-Embedder-Policy', 'require-corp');
    }
    next();
});

// Tesseract.js OCR Setup
const { createWorker } = require('tesseract.js');
let ocrWorker = null;
(async () => {
    try {
        ocrWorker = await createWorker('eng');
        console.log('  📷 Tesseract.js OCR Engine initialized');
    } catch (e) {
        console.warn('  ⚠️ Tesseract.js initialization notice:', e.message);
    }
})();

// POST /api/ocr endpoint for Step 1 OCR scanning
app.post('/api/ocr', async (req, res) => {
    try {
        const { image } = req.body;
        if (!image) {
            return res.status(400).json({ success: false, error: 'No image provided' });
        }
        let text = '';
        if (ocrWorker) {
            const ret = await ocrWorker.recognize(image);
            text = ret.data.text || '';
        } else {
            const worker = await createWorker('eng');
            const ret = await worker.recognize(image);
            text = ret.data.text || '';
            await worker.terminate();
        }
        res.json({ success: true, text: text.trim() });
    } catch (err) {
        console.error('OCR Endpoint Error:', err);
        res.json({ success: false, text: '', error: err.message });
    }
});

// In-memory Pharmacy / HIS Queue
let prescriptionQueue = [
    {
        id: 1,
        hn: 'HN-100293',
        patient: 'สมชาย รักดี (Somchai)',
        age: 45,
        weight: 70,
        diagnosis: 'Acute Pharyngitis (คออักเสบเฉียบพลัน)',
        doctor: 'นพ.สมศักดิ์ รักรักษา',
        allergies: 'None',
        medicines: [
            { drug: 'CLARID', qty: 5, status: 'Waiting' },
            { drug: 'TORRENT', qty: 3, status: 'Waiting' }
        ],
        status: 'New',
        clinicalVerified: false
    },
    {
        id: 2,
        hn: 'HN-209384',
        patient: 'สิตา สุขสบาย (Sita)',
        age: 32,
        weight: 52,
        diagnosis: 'Gastritis (โรคกระเพาะอาหารอักเสบ)',
        doctor: 'พญ.นภา สว่างจิต',
        allergies: 'Penicillin',
        medicines: [
            { drug: 'DOSANAC', qty: 6, status: 'Waiting' },
            { drug: 'FESPA 500', qty: 10, status: 'Waiting' }
        ],
        status: 'New',
        clinicalVerified: false
    },
    {
        id: 3,
        hn: 'HN-305819',
        patient: 'วีระชัย มีสุข (Weerachai)',
        age: 28,
        weight: 65,
        diagnosis: 'Allergic Rhinitis (โรคภูมิแพ้อากาศ)',
        doctor: 'นพ.สมศักดิ์ รักรักษา',
        allergies: 'None',
        medicines: [
            { drug: 'Z-DEEN', qty: 10, status: 'Waiting' },
            { drug: 'RHINOTAPP', qty: 5, status: 'Waiting' }
        ],
        status: 'New',
        clinicalVerified: false
    },
    {
        id: 4,
        hn: 'HN-409122',
        patient: 'อำนวย รัตนโชติ (Amnuay)',
        age: 58,
        weight: 78,
        diagnosis: 'Type 2 Diabetes & Gout (เบาหวานและโรคเกาต์)',
        doctor: 'พญ.นภา สว่างจิต',
        allergies: 'Aspirin',
        medicines: [
            { drug: 'FORMIN500', qty: 14, status: 'Waiting' },
            { drug: 'DOXIN', qty: 10, status: 'Waiting' },
            { drug: 'Z-DEEN', qty: 10, status: 'Waiting' }
        ],
        status: 'New',
        clinicalVerified: false
    },
    {
        id: 5,
        hn: 'HN-518290',
        patient: 'กัญญา ศิริพงษ์ (Kanya)',
        age: 36,
        weight: 55,
        diagnosis: 'Bacterial Infection & Dyspepsia (ภาวะติดเชื้อแบคทีเรียและแน่นท้อง)',
        doctor: 'นพ.สมศักดิ์ รักรักษา',
        allergies: 'None',
        medicines: [
            { drug: 'CEFLOX 500', qty: 10, status: 'Waiting' },
            { drug: 'ANTACILPLUS', qty: 8, status: 'Waiting' },
            { drug: 'CA-R-BON', qty: 10, status: 'Waiting' }
        ],
        status: 'New',
        clinicalVerified: false
    }
];

// GET prescriptions queue
app.get('/api/queue', (req, res) => {
    res.json(prescriptionQueue);
});

// POST new prescription (Doctor CPOE submission)
app.post('/api/queue', (req, res) => {
    const rx = req.body;
    if (!rx.patient || !rx.medicines || rx.medicines.length === 0) {
        return res.status(400).json({ error: 'Invalid prescription data' });
    }
    const newRx = {
        id: Date.now(),
        hn: rx.hn || `HN-${Math.floor(100000 + Math.random() * 900000)}`,
        patient: rx.patient,
        age: rx.age || 30,
        weight: rx.weight || 60,
        diagnosis: rx.diagnosis || 'General Checkup',
        doctor: rx.doctor || 'นพ.สมชายสั่งยา',
        allergies: rx.allergies || 'None',
        medicines: rx.medicines.map(m => ({
            drug: m.drug,
            qty: m.qty,
            status: 'Waiting'
        })),
        status: 'New',
        clinicalVerified: false
    };
    prescriptionQueue.push(newRx);
    res.status(201).json(newRx);
});

// PUT update prescription properties
app.put('/api/queue/:id', (req, res) => {
    const id = parseInt(req.params.id);
    const updates = req.body;
    const idx = prescriptionQueue.findIndex(item => item.id === id);
    if (idx === -1) {
        return res.status(404).json({ error: 'Prescription not found' });
    }
    const item = prescriptionQueue[idx];
    if (updates.status !== undefined) item.status = updates.status;
    if (updates.clinicalVerified !== undefined) item.clinicalVerified = updates.clinicalVerified;
    if (updates.medicines !== undefined) item.medicines = updates.medicines;
    
    res.json(item);
});

// DELETE remove prescription from queue
app.delete('/api/queue/:id', (req, res) => {
    const id = parseInt(req.params.id);
    const idx = prescriptionQueue.findIndex(item => item.id === id);
    if (idx === -1) {
        return res.status(404).json({ error: 'Prescription not found' });
    }
    prescriptionQueue.splice(idx, 1);
    res.status(204).end();
});

// Serve static files from the current directory
app.use(express.static(__dirname));

// Direct root request to index.html
app.get('/', (req, res) => {
    res.sendFile(path.join(__dirname, 'index.html'));
});

const os = require('os');

function getLocalIpAddress() {
    const interfaces = os.networkInterfaces();
    for (const name of Object.keys(interfaces)) {
        for (const iface of interfaces[name]) {
            if (iface.family === 'IPv4' && !iface.internal) {
                return iface.address;
            }
        }
    }
    return '127.0.0.1';
}

const localIp = getLocalIpAddress();

// Start HTTP Server on 3000
app.listen(PORT, () => {
    console.log(`===================================================`);
    console.log(`  🌐 HTTP Web App is running!                      `);
    console.log(`  Local Access:   http://localhost:${PORT}          `);
    console.log(`  Network Access: http://${localIp}:${PORT}        `);
    console.log(`===================================================`);
});
