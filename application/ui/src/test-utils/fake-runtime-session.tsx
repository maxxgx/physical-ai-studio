import { ReactNode, useMemo, useState } from 'react';

import { rs } from '@rstest/core';

import { SchemaAckMessage, SchemaObservationMessage, SchemaSessionState } from '../api/openapi-spec';
import {
    Channel,
    RuntimeSessionContext,
    RuntimeSessionContextValue,
} from '../features/runtime-session/runtime-session-provider';

export type FakeSend = RuntimeSessionContextValue['send'];

/** A session command the page sent, as the fake recorded it. */
export type SentCommand = Parameters<FakeSend>[0];

export interface FakeSession {
    value: RuntimeSessionContextValue;
    sent: SentCommand[];
    observations: Channel<SchemaObservationMessage>;
    setState: (state: SchemaSessionState | null) => void;
}

/**
 * A runtime session that is only what the test says: its state (changeable with ``setState``), observations the test
 * publishes, and every command the page sends recorded and acknowledged by ``answer`` (ok by default).
 */
export const createFakeSession = (
    state: SchemaSessionState | null,
    answer: (command: SentCommand) => Promise<SchemaAckMessage> | SchemaAckMessage = () => ({
        type: 'ack',
        request_id: 'request',
        ok: true,
    })
) => {
    const sent: SentCommand[] = [];
    const observations = new Channel<SchemaObservationMessage>();
    const frames = new Map<string, Channel<Blob>>();
    const send = rs.fn(async (command: SentCommand) => {
        sent.push(command);
        return answer(command);
    });
    let setStateOuter: (state: SchemaSessionState | null) => void = () => undefined;

    const Provider = ({ children }: { children: ReactNode }) => {
        const [current, setCurrent] = useState(state);
        setStateOuter = setCurrent;
        const value = useMemo<RuntimeSessionContextValue>(
            () => ({
                draft: null,
                environmentLoad: null,
                state: current,
                error: null,
                statuses: {},
                loading: null,
                isLoading: false,
                isSettling: false,
                observations,
                frame: (key: string) => {
                    let channel = frames.get(key);
                    if (channel === undefined) {
                        channel = new Channel<Blob>();
                        frames.set(key, channel);
                    }
                    return channel;
                },
                send,
                retry: rs.fn(),
            }),
            [current]
        );
        return <RuntimeSessionContext.Provider value={value}>{children}</RuntimeSessionContext.Provider>;
    };

    return {
        Provider,
        sent,
        send,
        observations,
        setState: (next: SchemaSessionState | null) => setStateOuter(next),
    };
};
