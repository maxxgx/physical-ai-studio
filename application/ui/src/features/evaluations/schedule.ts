export type ScheduleOrder = 'blocked' | 'same' | 'abba';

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
 * scene, so the model that ends a scene starts the next one. ``same``: the same, in pick order in every scene.
 * ``abba``: in each scene, rounds of one trial per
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
        if (order === 'blocked' || order === 'same') {
            const ordered = order === 'blocked' && sceneIndex % 2 === 1 ? models.toReversed() : models;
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

/** How many times the scene changes from one trial to the next. */
export const countSceneChanges = (plan: readonly PlannedTrial[]): number =>
    countSwaps(plan.map((run) => run.sceneIndex));

/** The orders setup offers, by what they do. */
export const ORDER_LABELS: Record<ScheduleOrder, string> = {
    blocked: 'Reverse order each scene',
    same: 'Same order each scene',
    abba: 'Alternate within a scene',
};

/**
 * The orders worth offering for this plan: each once, the first of any that would run the same trials in the same
 * order (with one trial per scene, alternating is the same order every scene).
 */
export const distinctOrders = (sceneCount: number, modelCount: number, trialsPerScene: number): ScheduleOrder[] => {
    const seen = new Set<string>();
    return (['blocked', 'same', 'abba'] as const).filter((order) => {
        const key = JSON.stringify(
            planSchedule(sceneCount, modelCount, trialsPerScene, order).map((run) => [run.sceneIndex, run.modelIndex])
        );
        if (seen.has(key)) {
            return false;
        }
        seen.add(key);
        return true;
    });
};
