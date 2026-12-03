import { useCallback, useState } from 'react';

const STORAGE_KEY = 'physicalai:evaluation:endTone';

const readStored = () => {
    try {
        return window.localStorage.getItem(STORAGE_KEY) === 'on';
    } catch {
        return false;
    }
};

/** Two short beeps, so the operator need not watch the clock. */
const beep = () => {
    try {
        const context = new AudioContext();
        [0, 0.22].forEach((offset) => {
            const oscillator = context.createOscillator();
            const gain = context.createGain();
            oscillator.frequency.value = 880;
            gain.gain.setValueAtTime(0.0001, context.currentTime + offset);
            gain.gain.exponentialRampToValueAtTime(0.25, context.currentTime + offset + 0.02);
            gain.gain.exponentialRampToValueAtTime(0.0001, context.currentTime + offset + 0.16);
            oscillator.connect(gain).connect(context.destination);
            oscillator.start(context.currentTime + offset);
            oscillator.stop(context.currentTime + offset + 0.18);
        });
        window.setTimeout(() => void context.close(), 800);
    } catch {
        // No audio here (a test, a locked-down browser): the clock still shows.
    }
};

/** The end-of-trial tone: muted by default, the operator's choice kept in this browser. */
export const useEndTone = () => {
    const [isOn, setIsOn] = useState(readStored);

    const toggle = useCallback(() => {
        setIsOn((previous) => {
            const next = !previous;
            try {
                window.localStorage.setItem(STORAGE_KEY, next ? 'on' : 'off');
            } catch {
                // Kept for this page only.
            }
            if (next) {
                beep();
            }
            return next;
        });
    }, []);

    const play = useCallback(() => {
        if (isOn) {
            beep();
        }
    }, [isOn]);

    return { isOn, toggle, play };
};
