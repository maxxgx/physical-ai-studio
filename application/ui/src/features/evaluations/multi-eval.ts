import {
    SchemaEvaluation,
    SchemaEvaluationSummary,
    SchemaEvaluationTrial,
    SchemaMultiEvalConfig,
} from '../../api/openapi-spec';

export type ItemOutcome = 'success' | 'fail';

export const MAX_MULTI_EVAL_ITEMS = 100;

export const isMultiEval = (
    evaluation: Pick<SchemaEvaluationSummary, 'multi_eval'> | null | undefined
): evaluation is Pick<SchemaEvaluationSummary, 'multi_eval'> & { multi_eval: SchemaMultiEvalConfig } =>
    evaluation?.multi_eval != null;

/** Target item count for one trial's scene, or ``null`` for standard / open-ended multi-eval. */
export const trialTargetCount = (
    multiEval: SchemaMultiEvalConfig | null | undefined,
    sceneId: string | null | undefined
): number | null => {
    if (!multiEval) {
        return null;
    }
    if (sceneId && multiEval.scene_counts && typeof multiEval.scene_counts[sceneId] === 'number') {
        return multiEval.scene_counts[sceneId];
    }
    return multiEval.target_count ?? null;
};

/** Normalize a trial's item outcomes; pads unlogged items as fail when finalized on a fixed-target trial. */
export const trialItemOutcomes = (
    trial: Pick<SchemaEvaluationTrial, 'item_outcomes' | 'status' | 'scene_id'>,
    multiEval: SchemaMultiEvalConfig | null | undefined
): ItemOutcome[] => {
    const raw: ItemOutcome[] = (trial.item_outcomes ?? []).filter(
        (o): o is ItemOutcome => o === 'success' || o === 'fail'
    );
    const target = trialTargetCount(multiEval, trial.scene_id);
    if (target == null) {
        return raw;
    }
    const clamped = raw.slice(0, target);
    if (trial.status === 'scored' && clamped.length < target) {
        return [...clamped, ...Array.from({ length: target - clamped.length }, (): ItemOutcome => 'fail')];
    }
    return clamped;
};

/** Counts for a single multi-eval trial. */
export const trialItemCounts = (
    trial: Pick<SchemaEvaluationTrial, 'item_outcomes' | 'status' | 'scene_id'>,
    multiEval: SchemaMultiEvalConfig | null | undefined
) => {
    const outcomes = trialItemOutcomes(trial, multiEval);
    const target = trialTargetCount(multiEval, trial.scene_id);
    const succeeded = outcomes.filter((o) => o === 'success').length;
    const failed = outcomes.filter((o) => o === 'fail').length;
    const total = target ?? outcomes.length;
    const rate = total > 0 ? succeeded / total : null;
    const isFullPass = target !== null ? succeeded >= target : outcomes.length > 0 && failed === 0;
    const isPartial = succeeded > 0 && !isFullPass;
    return { outcomes, target, succeeded, failed, logged: outcomes.length, total, rate, isFullPass, isPartial };
};

/** Aggregate item counts over a set of trials (only scored trials contribute). */
export const aggregateItems = (
    trials: Pick<SchemaEvaluationTrial, 'item_outcomes' | 'status' | 'scene_id' | 'result'>[],
    multiEval: SchemaMultiEvalConfig | null | undefined
) => {
    const scored = trials.filter((t) => t.status === 'scored');
    let succeeded = 0;
    let total = 0;
    let fullPasses = 0;
    for (const trial of scored) {
        const counts = trialItemCounts(trial, multiEval);
        succeeded += counts.succeeded;
        total += counts.total;
        if (trial.result === 'success') {
            fullPasses += 1;
        }
    }
    return {
        scoredCount: scored.length,
        fullPasses,
        succeeded,
        total,
        rate: total > 0 ? succeeded / total : null,
        avgPerTrial: scored.length > 0 ? succeeded / scored.length : null,
    };
};

/** Format one multi-eval trial fraction, e.g. ``"3/5"`` or ``"4/5"`` (open-ended). */
export const formatItemFraction = (succeeded: number, total: number): string => `${succeeded}/${total}`;

/** Human label for a multi-eval config, e.g. ``"Multi-eval · 5 items/trial"`` or ``"Multi-eval · Open-ended"``. */
export const multiEvalSummaryLabel = (
    multiEval: SchemaMultiEvalConfig | null | undefined,
    scenes?: SchemaEvaluation['scenes']
): string => {
    if (!multiEval) {
        return 'Standard (Pass/Fail)';
    }
    const overrides = Object.keys(multiEval.scene_counts ?? {}).length;
    if (multiEval.target_count == null && overrides === 0) {
        return 'Multi-eval · Open-ended';
    }
    if (overrides > 0 && scenes && scenes.length > 0) {
        const counts = scenes.map((s) => trialTargetCount(multiEval, s.id));
        const unique = [...new Set(counts)];
        if (unique.length === 1 && unique[0] != null) {
            return `Multi-eval · ${unique[0]} items/trial`;
        }
        return `Multi-eval · ${counts.map((c) => (c == null ? '∞' : c)).join('/')} items`;
    }
    return `Multi-eval · ${multiEval.target_count} items/trial`;
};
