import { createContext, ReactNode, useCallback, useContext, useMemo, useState } from 'react';

import { useSearchParams } from 'react-router';

/** The evaluation the workspace runs, kept in the URL so a reload comes back to it. */
const EVALUATION_PARAM = 'evaluation';
/** A model to select in a new evaluation's setup (the Models page's Evaluate…). */
const MODEL_PARAM = 'model_id';

interface EvaluationContextValue {
    /** Whether the workspace shows Evaluate mode. */
    isActive: boolean;
    evaluationId: string | null;
    setEvaluationId: (id: string | null) => void;
    preselectedModelId: string | null;
    isResultsOpen: boolean;
    setResultsOpen: (open: boolean) => void;
}

const EvaluationContext = createContext<EvaluationContextValue | null>(null);

/** Held above the mode panels, which unmount on a mode switch: the evaluation outlives them. */
export const EvaluationProvider = ({ isActive, children }: { isActive: boolean; children: ReactNode }) => {
    const [searchParams, setSearchParams] = useSearchParams();
    const [isResultsOpen, setResultsOpen] = useState(false);
    const evaluationId = searchParams.get(EVALUATION_PARAM);
    const preselectedModelId = searchParams.get(MODEL_PARAM);

    const setEvaluationId = useCallback(
        (id: string | null) => {
            setResultsOpen(false);
            setSearchParams(
                (previous) => {
                    const next = new URLSearchParams(previous);
                    if (id === null) {
                        next.delete(EVALUATION_PARAM);
                    } else {
                        next.set(EVALUATION_PARAM, id);
                    }
                    return next;
                },
                { replace: true }
            );
        },
        [setSearchParams]
    );

    const value = useMemo(
        () => ({ isActive, evaluationId, setEvaluationId, preselectedModelId, isResultsOpen, setResultsOpen }),
        [isActive, evaluationId, setEvaluationId, preselectedModelId, isResultsOpen]
    );
    return <EvaluationContext.Provider value={value}>{children}</EvaluationContext.Provider>;
};

export const useEvaluationContext = () => {
    const context = useContext(EvaluationContext);
    if (context === null) {
        throw new Error('useEvaluationContext must be used within an EvaluationProvider');
    }
    return context;
};

export const useOptionalEvaluationContext = () => useContext(EvaluationContext);
