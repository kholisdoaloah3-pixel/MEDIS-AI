// speak.js - High-quality, robust Text-to-Speech library wrapper
// Uses Google TTS via HTML5 Audio as primary (natural voice) and Web Speech API as fallback.

let isSpeechSynthesisUnlocked = false;
let localThaiVoice = null;

// Preload local voices for fallback mode
function loadLocalVoices() {
    if ('speechSynthesis' in window) {
        const voices = window.speechSynthesis.getVoices();
        localThaiVoice = voices.find(v => v.lang === 'th-TH' || v.lang.startsWith('th'));
        console.log('speak.js local fallback - Thai voice:', localThaiVoice ? localThaiVoice.name : 'None');
    }
}

if ('speechSynthesis' in window) {
    window.speechSynthesis.onvoiceschanged = loadLocalVoices;
    loadLocalVoices();

    // Unlock Web Speech API on first click/touch to respect browser autoplay policies
    const unlockSpeech = () => {
        try {
            const u = new SpeechSynthesisUtterance('');
            window.speechSynthesis.speak(u);
            isSpeechSynthesisUnlocked = true;
            console.log('speak.js: Web Speech API unlocked');
        } catch (e) {
            console.warn('speak.js: Web Speech API unlock failed:', e);
        }
        document.removeEventListener('click', unlockSpeech);
        document.removeEventListener('touchstart', unlockSpeech);
    };
    document.addEventListener('click', unlockSpeech);
    document.addEventListener('touchstart', unlockSpeech);
}

// Keep reference to any active audio playing to stop/interrupt it
let activeAudio = null;

/**
 * Pronounce text in Thai
 * @param {string} text - The pill label ('Antacil', 'OREDA', etc.)
 * @param {function} [onEndCallback] - Optional callback when speech ends
 */
window.speak = function(text, onEndCallback) {
    // Map text label to natural Thai pronunciation
    let pronunciationText = text;
    if (text === 'Antacil') {
        pronunciationText = 'แอนตาซิล';
    } else if (text === 'OREDA') {
        pronunciationText = 'โอรีด้า';
    }

    console.log(`speak.js: Preparing to speak "${pronunciationText}"`);

    // Stop any currently playing audio stream
    if (activeAudio) {
        activeAudio.pause();
        activeAudio = null;
    }

    // Try Google Translate TTS via HTML5 Audio first (provides high-quality natural Thai voice)
    const googleTtsUrl = `https://translate.google.com/translate_tts?ie=UTF-8&tl=th&client=tw-ob&q=${encodeURIComponent(pronunciationText)}`;
    
    const audio = new Audio(googleTtsUrl);
    activeAudio = audio;

    audio.onended = () => {
        if (onEndCallback) onEndCallback();
    };

    audio.onerror = (err) => {
        console.warn('speak.js: Google TTS audio failed. Falling back to native Web Speech API...', err);
        speakNativeFallback(pronunciationText, onEndCallback);
    };

    // Attempt to play HTML5 Audio (requires user gesture unlock implicitly, but usually allowed since user clicked 'Start Scan')
    audio.play().then(() => {
        console.log('speak.js: Playing Google TTS audio for:', pronunciationText);
    }).catch(playErr => {
        console.warn('speak.js: HTML5 Audio play blocked. Falling back to Web Speech API...', playErr);
        speakNativeFallback(pronunciationText, onEndCallback);
    });
};

// Fallback to local native Web Speech API if network or audio block occurs
function speakNativeFallback(text, onEndCallback) {
    if (!('speechSynthesis' in window)) {
        console.error('speak.js fallback: Web Speech API is not supported in this browser.');
        return;
    }

    // Cancel ongoing speech to maintain instant feedback
    window.speechSynthesis.cancel();

    const utterance = new SpeechSynthesisUtterance(text);
    if (localThaiVoice) {
        utterance.voice = localThaiVoice;
    }
    utterance.lang = 'th-TH';
    utterance.rate = 0.95;
    utterance.pitch = 1.0;

    if (onEndCallback) {
        utterance.onend = onEndCallback;
    }

    // Delay speaking to prevent browser queue freezes
    setTimeout(() => {
        window.speechSynthesis.speak(utterance);
        console.log('speak.js fallback speaking:', text);
    }, 100);
}
