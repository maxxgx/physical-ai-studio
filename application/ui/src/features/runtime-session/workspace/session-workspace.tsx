import { ReactNode, Suspense, useState } from 'react';

import { Button, Divider, Flex, Grid, Item, Loading, minmax, Picker, Text, View } from '@geti-ui/ui';

import { SessionPartName, useRuntimeSession } from '../runtime-session-provider';
import { SessionViewer } from '../session-viewer';
import { InferenceMode } from './inference-mode';
import { InferenceSettingsProvider } from './inference-settings';
import { PartControlsProvider, usePartControls } from './part-controls';
import { PartsPanel } from './parts-panel';
import { RecordMode } from './record-mode';

import classes from './session-workspace.module.css';

/**
 * One way of working with the session: the parts it needs, and its side bar panel, which
 * drives the follower with the mode's own control. Modes are combined deliberately, as a
 * mode of their own (human in the loop), not by showing several panels at once.
 */
interface WorkspaceMode {
    key: ModeKey;
    label: string;
    needs: SessionPartName[];
    panel: ReactNode;
}

export type ModeKey = 'record' | 'inference';

const MODES: WorkspaceMode[] = [
    { key: 'record', label: 'Record', needs: ['environment', 'dataset'], panel: <RecordMode /> },
    { key: 'inference', label: 'Inference', needs: ['environment', 'model'], panel: <InferenceMode /> },
];

const ARTICLE: Record<SessionPartName, string> = {
    environment: 'an environment',
    dataset: 'a dataset',
    model: 'a model',
};

/** What a mode needs that the session has not loaded, each with a way to load it. */
const MissingParts = ({ needs }: { needs: SessionPartName[] }) => {
    const { state, isSettling } = useRuntimeSession();
    const { pendingPart, act } = usePartControls();
    const missing = needs.filter((part) => state?.[part] == null);

    if (missing.length === 0 || isSettling) {
        return null;
    }
    return (
        <View backgroundColor='gray-200' padding='size-150' borderRadius='regular'>
            <Flex direction='column' gap='size-100'>
                {missing.map((part) => (
                    <Flex key={part} alignItems='center' justifyContent='space-between' gap='size-100'>
                        <Text>Needs {ARTICLE[part]}.</Text>
                        <Button
                            variant='secondary'
                            isPending={pendingPart === part}
                            // The dataset and the model load onto an environment.
                            isDisabled={part !== 'environment' && state?.environment == null}
                            onPress={() => act(part, 'swap')}
                        >
                            Load {part}…
                        </Button>
                    </Flex>
                ))}
            </Flex>
        </View>
    );
};

/**
 * The session's robot and cameras in a dock, with a side bar: what is loaded, the mode, and the
 * selected mode's panel. Every mode is always there and says what it misses; entry points
 * (record, run model) only choose what is loaded first and which mode is selected.
 */
export const SessionWorkspace = ({ initialMode, cancelHref }: { initialMode: ModeKey; cancelHref: string }) => {
    const { send } = useRuntimeSession();
    const [modeKey, setModeKey] = useState(initialMode);
    const mode = MODES.find((candidate) => candidate.key === modeKey) ?? MODES[0];

    const selectMode = (key: ModeKey) => {
        if (key === modeKey) {
            return;
        }
        // Each mode drives the follower its own way; hold it while switching.
        void send({ command: 'set_control', control: null });
        setModeKey(key);
    };

    return (
        <PartControlsProvider>
            {/* Above the mode panels, which unmount on a mode switch: the inference settings outlive them. */}
            <InferenceSettingsProvider>
                <WorkspaceLayout mode={mode} onSelectMode={selectMode} cancelHref={cancelHref} />
            </InferenceSettingsProvider>
        </PartControlsProvider>
    );
};

const SIDEBAR_WIDTH = 'size-4600';

const WorkspaceLayout = ({
    mode,
    onSelectMode,
    cancelHref,
}: {
    mode: WorkspaceMode;
    onSelectMode: (key: ModeKey) => void;
    cancelHref: string;
}) => {
    const { state, isSettling } = useRuntimeSession();

    return (
        <Grid
            columns={[minmax(0, '1fr'), SIDEBAR_WIDTH]}
            gap='size-200'
            height='100%'
            minHeight={0}
            UNSAFE_style={{ gridTemplateRows: minmax(0, '1fr') }}
        >
            <SessionViewer cancelHref={cancelHref} layout='row' />
            <View backgroundColor='gray-100' padding='size-200' overflow='auto' minHeight={0}>
                <Flex direction='column' gap='size-200'>
                    <Suspense fallback={<Loading mode='inline' />}>
                        <PartsPanel />
                    </Suspense>
                    <Divider size='S' />
                    <Picker
                        label='Mode'
                        width='100%'
                        items={MODES}
                        selectedKey={mode.key}
                        onSelectionChange={(key) => key !== null && onSelectMode(key as ModeKey)}
                        isDisabled={state?.dataset?.is_recording}
                    >
                        {(candidate) => <Item key={candidate.key}>{candidate.label}</Item>}
                    </Picker>
                    <MissingParts needs={mode.needs} />
                    {isSettling ? (
                        <SessionSkeleton />
                    ) : (
                        <Suspense fallback={<Loading mode='inline' />}>{mode.panel}</Suspense>
                    )}
                </Flex>
            </View>
        </Grid>
    );
};

/**
 * Until the session has answered and loaded the page's environment once: what the mode needs is not known yet, so
 * neither "needs an environment" nor the mode's own disconnected state is shown meanwhile.
 */
const SessionSkeleton = () => (
    <div className={classes.skeleton} role='status' aria-label='Loading the session' aria-busy>
        <div className={classes.skeletonBlock} style={{ height: 'var(--spectrum-global-dimension-size-2400)' }} />
        <div className={classes.skeletonBlock} style={{ height: 'var(--spectrum-global-dimension-size-1600)' }} />
        <div className={classes.skeletonRow}>
            <div className={classes.skeletonBlock} />
            <div className={classes.skeletonBlock} />
        </div>
    </div>
);
