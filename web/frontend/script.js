const dropArea = document.getElementById('drop-area');
const loading = document.getElementById('loading');
const results = document.getElementById('results');
let ecgChart = null;

// Drag and Drop Events
['dragenter', 'dragover', 'dragleave', 'drop'].forEach(eventName => {
    dropArea.addEventListener(eventName, preventDefaults, false);
});

function preventDefaults(e) {
    e.preventDefault();
    e.stopPropagation();
}

['dragenter', 'dragover'].forEach(eventName => {
    dropArea.addEventListener(eventName, highlight, false);
});

['dragleave', 'drop'].forEach(eventName => {
    dropArea.addEventListener(eventName, unhighlight, false);
});

function highlight(e) {
    dropArea.classList.add('highlight');
}

function unhighlight(e) {
    dropArea.classList.remove('highlight');
}

dropArea.addEventListener('drop', handleDrop, false);

function handleDrop(e) {
    const dt = e.dataTransfer;
    const files = dt.files;
    handleFiles(files);
}

function handleFiles(files) {
    if (files.length > 0) {
        uploadFile(files[0]);
    }
}

async function uploadFile(file) {
    // UI Reset
    results.classList.add('hidden');
    loading.classList.remove('hidden');

    const formData = new FormData();
    formData.append('file', file);

    try {
        const response = await fetch('/predict', {
            method: 'POST',
            body: formData
        });

        if (!response.ok) {
            throw new Error('Analysis failed');
        }

        const data = await response.json();
        showResults(data);
    } catch (error) {
        alert("Error: " + error.message);
    } finally {
        loading.classList.add('hidden');
    }
}

function showResults(data) {
    results.classList.remove('hidden');

    // Status text
    const conditionText = document.getElementById('condition-text');
    conditionText.innerText = data.status;

    // Criticality Color Logic
    const critText = document.getElementById('criticality-text');
    critText.innerText = data.criticality;
    critText.className = 'value'; // reset
    if (data.criticality.includes('High') || data.criticality.includes('HIGH')) {
        critText.classList.add('critical-high');
    } else if (data.criticality.includes('Medium')) {
        critText.classList.add('critical-medium');
    } else {
        critText.classList.add('critical-low');
    }

    // Confidence
    document.getElementById('confidence-text').innerText = data.confidence.toFixed(1) + '%';

    // Surgery
    const surgeryCard = document.getElementById('surgery-card');
    const surgeryText = document.getElementById('surgery-text');

    if (data.surgery_needed) {
        surgeryCard.className = 'metric-card surgery-yes';
        surgeryText.innerText = "YES";
    } else {
        surgeryCard.className = 'metric-card surgery-no';
        surgeryText.innerText = "NO";
    }

    // Render Chart
    renderChart(data.signal_preview);
}

function renderChart(signalData) {
    const ctx = document.getElementById('ecgChart').getContext('2d');

    // Create labels (0 to N)
    const labels = signalData.map((_, i) => i);

    if (ecgChart) {
        ecgChart.destroy();
    }

    ecgChart = new Chart(ctx, {
        type: 'line',
        data: {
            labels: labels,
            datasets: [{
                label: 'ECG Signal',
                data: signalData,
                borderColor: '#3b82f6',
                borderWidth: 2,
                pointRadius: 0,
                tension: 0.4
            }]
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            plugins: {
                legend: { display: false }
            },
            scales: {
                x: { display: false },
                y: {
                    grid: { color: '#334155' },
                    ticks: { color: '#94a3b8' }
                }
            }
        }
    });
}
