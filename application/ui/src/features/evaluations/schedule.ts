export type ScheduleOrder = 'blocked' | 'abba';

export interface PlannedTrial {
    index: number;
    sceneIndex: number;
    modelIndex: number;
    repeat: number;
}

/**
 * The trials in the order they run, as the backend fixes them (``evaluation_schedule.py``).
 *
 * ``blocked``: in each scene, every trial of one model, then the next; the model order reverses every other
 * scene, so the model that ends a scene starts the next one. ``abba``: in each scene, rounds of one trial per
 * model, the order reversed every other round.
 */
export const planSchedule = (
    sceneCount: number,
    modelCount: number,
    trialsPerScene: number,
    order: ScheduleOrder
): PlannedTrial[] => {
    const models = Array.from({ length: modelCount }, (_, index) => index);
    const runs: Omit<PlannedTrial, 'index'>[] = [];
    for (let sceneIndex = 0; sceneIndex < sceneCount; sceneIndex++) {
        if (order === 'blocked') {
            const ordered = sceneIndex % 2 === 0 ? models : models.toReversed();
            ordered.forEach((modelIndex) => {
                for (let repeat = 0; repeat < trialsPerScene; repeat++) {
                    runs.push({ sceneIndex, modelIndex, repeat });
                }
            });
        } else {
            for (let repeat = 0; repeat < trialsPerScene; repeat++) {
                const ordered = repeat % 2 === 0 ? models : models.toReversed();
                ordered.forEach((modelIndex) => runs.push({ sceneIndex, modelIndex, repeat }));
            }
        }
    }
    return runs.map((run, index) => ({ ...run, index }));
};

/** How many times the model changes from one trial to the next. */
export const countSwaps = (modelSequence: readonly (number | string)[]): number =>
    modelSequence.reduce<number>(
        (swaps, model, index) => (index > 0 && model !== modelSequence[index - 1] ? swaps + 1 : swaps),
        0
    );

/** A, B, C… for the models of a schedule preview. */
export const modelLetter = (index: number) => String.fromCharCode(65 + index);
