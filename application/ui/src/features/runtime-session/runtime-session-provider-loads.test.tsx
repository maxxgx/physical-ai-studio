// Copyright (C) 2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0

import { useEffect } from 'react';

import { describe, expect, it, rs } from '@rstest/core';
import { act, render, screen } from '@testing-library/react';

import { RuntimeSessionProvider, useRuntimeSession } from './runtime-session-provider';

/** The socket as the provider sees it: what it sent, and a way to answer as the server. */
const socket = {
    sent: [] as Array<{ command: string; request_id: string; environment?: { name: string } }>,
    receive: (_message: object) => {},
};

/** The query of each socket the provider opened, in order. */
const opened: string[] = [];

rs.mock('react-use-websocket', () => ({
    default: (
        _url: string,
        options: { onMessage: (event: MessageEvent) => void; queryParams?: Record<string, unknown> }
    ) => {
        const query = JSON.stringify(options.queryParams ?? {});
        if (opened.at(-1) !== query) {
            opened.push(query);
        }
        socket.receive = (message) => options.onMessage({ data: JSON.stringify(message) } as MessageEvent);
        return { sendJsonMessage };
    },
}));

// Stable, as the library's is: the provider's load effect depends on it.
const sendJsonMessage = (message: (typeof socket.sent)[number]) => socket.sent.push(message);

const draft = (name: string) => ({ name, robots: [{ robot_id: name, tele_operator: { type: 'none' as const } }] });

type Session = ReturnType<typeof useRuntimeSession>;
let session: Session;
const Probe = ({ onSession }: { onSession: (value: Session) => void }) => {
    const value = useRuntimeSession();
    useEffect(() => {
        onSession(value);
    });
    return <span>{JSON.stringify(value.environmentLoad)}</span>;
};

describe('RuntimeSessionProvider environment loads', () => {
    it('keeps the newest load, whichever answers last', () => {
        render(
            <RuntimeSessionProvider project_id='project-1' environment={null}>
                <Probe
                    onSession={(value) => {
                        session = value;
                    }}
                />
            </RuntimeSessionProvider>
        );

        act(() => {
            void session.send({ command: 'load_environment', environment: draft('A'), unload_incompatible: false });
            void session.send({ command: 'load_environment', environment: draft('B'), unload_incompatible: false });
        });
        const [first, second] = socket.sent;
        // The first load fails only after the second was sent: its failure is not what the session is loading.
        act(() =>
            socket.receive({
                type: 'ack',
                request_id: first.request_id,
                ok: false,
                error: { message: 'Start the simulation', error_code: 'simulation_not_running' },
            })
        );
        expect(session.environmentLoad).toEqual({ draft: draft('B'), error: null });

        act(() => socket.receive({ type: 'ack', request_id: second.request_id, ok: true }));
        expect(session.environmentLoad).toEqual({ draft: draft('B'), error: null });
        expect(screen.getByText(/"B"/)).toBeInTheDocument();
    });

    it('keeps why an environment failed while it loads again, until it answers', () => {
        socket.sent = [];
        render(
            <RuntimeSessionProvider project_id='project-1' environment={null}>
                <Probe
                    onSession={(value) => {
                        session = value;
                    }}
                />
            </RuntimeSessionProvider>
        );
        const notRunning = { message: 'Start the simulation', error_code: 'simulation_not_running' };

        act(() => {
            void session.send({ command: 'load_environment', environment: draft('A'), unload_incompatible: false });
        });
        act(() => socket.receive({ type: 'ack', request_id: socket.sent[0].request_id, ok: false, error: notRunning }));
        act(() => {
            void session.send({ command: 'load_environment', environment: draft('A'), unload_incompatible: false });
        });
        // Its simulation was started, and A loads again: what recovers it stays shown meanwhile.
        expect(session.environmentLoad?.error?.error_code).toBe('simulation_not_running');

        act(() => socket.receive({ type: 'ack', request_id: socket.sent[1].request_id, ok: true }));
        expect(session.environmentLoad).toEqual({ draft: draft('A'), error: null });
    });
});

describe('RuntimeSessionProvider first answer', () => {
    it('settles once the session answered and the page’s environment was loaded into it', async () => {
        socket.sent = [];
        render(
            <RuntimeSessionProvider project_id='project-1' environment={draft('A')}>
                <Probe
                    onSession={(value) => {
                        session = value;
                    }}
                />
            </RuntimeSessionProvider>
        );
        // No session yet: what it lacks is not known.
        expect(session.isSettling).toBe(true);

        act(() => socket.receive({ type: 'state', data: { session_id: 'session-1' } }));
        // The session answered without an environment; the page's is on its way, not missing.
        expect(session.isSettling).toBe(true);
        await act(async () => {});
        // The load of the latest render: an earlier one may have been superseded.
        const unload = socket.sent.findLast(({ command }) => command === 'unload_environment');
        await act(async () => socket.receive({ type: 'ack', request_id: unload?.request_id ?? '', ok: true }));
        const load = socket.sent.findLast(({ command }) => command === 'load_environment');
        expect(session.isSettling).toBe(true);
        await act(async () => socket.receive({ type: 'ack', request_id: load?.request_id ?? '', ok: true }));
        expect(session.isSettling).toBe(false);
    });

    it('opens a new socket on retry once the session is gone', () => {
        opened.length = 0;
        render(
            <RuntimeSessionProvider project_id='project-1' environment={null}>
                <Probe
                    onSession={(value) => {
                        session = value;
                    }}
                />
            </RuntimeSessionProvider>
        );
        expect(opened).toHaveLength(1);
        act(() => session.retry());
        expect(opened).toHaveLength(2);
        expect(opened[1]).toContain('"attempt":1');
    });
});
