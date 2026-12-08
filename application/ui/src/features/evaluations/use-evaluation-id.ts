import { useParams } from 'react-router';

/** The evaluation the address names. */
export const useEvaluationId = () => {
    const { evaluation_id } = useParams<{ evaluation_id: string }>();
    if (evaluation_id === undefined) {
        throw new Error('Unknown evaluation_id parameter');
    }
    return evaluation_id;
};

/** Whether a failed read means the thing is not there (rather than unreachable). */
export const isNotFound = (error: unknown) =>
    typeof error === 'object' && error !== null && 'http_status' in error && error.http_status === 404;
