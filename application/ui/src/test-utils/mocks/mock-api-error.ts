import { HttpResponse } from 'msw';

/**
 * The backend's error body (``exception_handlers.py``), typed to fit any path's handler whatever its declared error
 * shape.
 */
export const apiError = (status: number, error_code: string, message = error_code, extra: object = {}): never =>
    HttpResponse.json({ error_code, message, http_status: status, ...extra }, { status }) as never;
