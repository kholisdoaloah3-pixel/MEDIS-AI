// Doctor CPOE System - JavaScript Logic
// Extracted from doctor.html for cleaner architecture

let rxMedicines = [];

// Generate a random Hospital Number for the patient
function generateNewHn() {
    const num = Math.floor(100000 + Math.random() * 900000);
    document.getElementById('patient-hn').value = `HN-${num}`;
}

// Initialize HN on page load
generateNewHn();

// Calculate total pill quantity: Dose × Frequency × Duration
function calculateQty() {
    const med = document.getElementById('med-select').value;
    const dose = parseInt(document.getElementById('med-dose').value);
    const freqVal = parseInt(document.getElementById('med-frequency').value);
    const duration = parseInt(document.getElementById('med-duration').value);

    if (!med || isNaN(dose) || isNaN(freqVal) || isNaN(duration) || duration < 1) {
        document.getElementById('calc-qty').textContent = 0;
        return 0;
    }

    const total = dose * freqVal * duration;
    document.getElementById('calc-qty').textContent = total;
    return total;
}

// Add a medicine to the prescription list
function addMedicineToRx() {
    const medSelect = document.getElementById('med-select');
    const drug = medSelect.value;
    const dose = parseInt(document.getElementById('med-dose').value);
    const freqSelect = document.getElementById('med-frequency');
    const freqTimes = parseInt(freqSelect.value);
    const freqText = freqSelect.options[freqSelect.selectedIndex].text.split(' ')[0];
    const duration = parseInt(document.getElementById('med-duration').value);
    const qty = calculateQty();

    if (!drug) {
        alert('Please select a drug.');
        return;
    }
    if (qty < 1) {
        alert('Please check quantity.');
        return;
    }

    // Prevent duplicate drugs
    if (rxMedicines.some(m => m.drug === drug)) {
        alert('This drug is already added to the prescription.');
        return;
    }

    rxMedicines.push({
        drug,
        dose: `${dose} tab(s)`,
        frequency: freqText,
        duration: `${duration} days`,
        qty
    });

    renderRxTable();
    
    // Reset inputs
    medSelect.selectedIndex = 0;
    document.getElementById('med-dose').selectedIndex = 0;
    freqSelect.selectedIndex = 0;
    document.getElementById('med-duration').value = 5;
    document.getElementById('calc-qty').textContent = 0;
}

// Remove a medicine from the prescription list by index
function removeRxMedicine(index) {
    rxMedicines.splice(index, 1);
    renderRxTable();
}

// Render the prescription medication table
function renderRxTable() {
    const tbody = document.getElementById('rx-tbody');
    const placeholder = document.getElementById('no-meds-placeholder');
    const submitBtn = document.getElementById('btn-submit-rx');
    
    tbody.innerHTML = '';
    
    if (rxMedicines.length === 0) {
        placeholder.style.display = 'block';
        submitBtn.disabled = true;
        return;
    }

    placeholder.style.display = 'none';
    submitBtn.disabled = false;

    rxMedicines.forEach((m, idx) => {
        const tr = document.createElement('tr');
        tr.innerHTML = `
            <td style="font-weight:600; color: var(--accent-cyan);">${m.drug}</td>
            <td>${m.dose} / ${m.frequency}</td>
            <td>${m.duration}</td>
            <td class="qty-col">${m.qty} pills</td>
            <td>
                <button class="btn-remove" onclick="removeRxMedicine(${idx})">&times;</button>
            </td>
        `;
        tbody.appendChild(tr);
    });
}

// Submit the prescription to the pharmacy queue via API
async function submitPrescription() {
    const hn = document.getElementById('patient-hn').value;
    const patient = document.getElementById('patient-name').value.trim();
    const age = parseInt(document.getElementById('patient-age').value);
    const weight = parseInt(document.getElementById('patient-weight').value);
    const diagnosis = document.getElementById('diagnosis').value.trim();
    const allergies = document.getElementById('allergies').value.trim();

    if (!patient) {
        alert('Please enter patient name.');
        return;
    }
    if (!diagnosis) {
        alert('Please enter a clinical diagnosis.');
        return;
    }
    if (rxMedicines.length === 0) {
        alert('Rx medicine list is empty.');
        return;
    }

    const payload = {
        hn,
        patient,
        age,
        weight,
        diagnosis,
        allergies,
        doctor: 'นพ.สมชาย รักรักษา',
        medicines: rxMedicines.map(m => ({
            drug: m.drug,
            qty: m.qty
        }))
    };

    try {
        const response = await fetch('/api/queue', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify(payload)
        });

        if (response.ok) {
            showSuccessPopup(`Prescription for ${patient} sent to pharmacy!`);
            
            // Reset page inputs
            document.getElementById('patient-name').value = '';
            document.getElementById('diagnosis').value = '';
            document.getElementById('allergies').value = 'None';
            rxMedicines = [];
            renderRxTable();
            generateNewHn();
        } else {
            alert('Failed to submit prescription to queue.');
        }
    } catch (err) {
        console.error('Submit API error:', err);
        alert('Error connecting to backend server.');
    }
}

// Show a success toast notification with a beep sound
function showSuccessPopup(message) {
    const container = document.getElementById('alert-container');
    const alertBox = document.createElement('div');
    alertBox.className = 'popup-alert';
    alertBox.innerHTML = `
        <span style="font-size: 1.5rem;">✔</span>
        <div>
            <strong style="color: var(--accent-emerald);">Success (ส่งสำเร็จ)</strong>
            <p style="font-size: 0.85rem; margin-top: 0.2rem; color: var(--text-primary);">${message}</p>
        </div>
    `;
    container.appendChild(alertBox);
    
    // Play a standard beep sound
    try {
        const audioCtx = new (window.AudioContext || window.webkitAudioContext)();
        const osc = audioCtx.createOscillator();
        osc.type = 'sine';
        osc.frequency.setValueAtTime(880, audioCtx.currentTime); // A5 note
        osc.connect(audioCtx.destination);
        osc.start();
        osc.stop(audioCtx.currentTime + 0.15);
    } catch(e) {}

    setTimeout(() => {
        alertBox.style.opacity = '0';
        alertBox.style.transform = 'translateY(-20px)';
        alertBox.style.transition = 'all 0.3s ease';
        setTimeout(() => alertBox.remove(), 300);
    }, 3000);
}
