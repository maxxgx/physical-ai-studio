import { Flex, Text } from '@geti-ui/ui';
import { clsx } from 'clsx';

import { countSwaps, modelLetter, planSchedule, ScheduleOrder } from '../schedule';

import classes from './setup.module.css';

const SHOWN_SCENES = 3;

/** The actual order trials run in, scene by scene, and how many model swaps it takes. */
export const SchedulePreview = ({
    sceneNames,
    modelCount,
    trialsPerScene,
    order,
}: {
    sceneNames: string[];
    modelCount: number;
    trialsPerScene: number;
    order: ScheduleOrder;
}) => {
    if (sceneNames.length === 0 || modelCount === 0) {
        return <Text UNSAFE_className={classes.hint}>Pick a scene set and models to see the sequence.</Text>;
    }
    const plan = planSchedule(sceneNames.length, modelCount, trialsPerScene, order);
    const swaps = countSwaps(plan.map(({ modelIndex }) => modelIndex));
    const hidden = sceneNames.length - SHOWN_SCENES;

    return (
        <Flex direction='column' gap='size-75' UNSAFE_className={classes.preview}>
            {sceneNames.slice(0, SHOWN_SCENES).map((name, sceneIndex) => (
                <div key={sceneIndex} className={classes.previewRow}>
                    <span className={classes.previewScene} title={name}>
                        {name || `Scene ${sceneIndex + 1}`}
                    </span>
                    <span className={classes.previewSequence}>
                        {plan
                            .filter((trial) => trial.sceneIndex === sceneIndex)
                            .map((trial) => (
                                <span
                                    key={trial.index}
                                    className={clsx(classes.previewChip, classes[`model${trial.modelIndex}`])}
                                >
                                    {modelLetter(trial.modelIndex)}
                                </span>
                            ))}
                    </span>
                </div>
            ))}
            {hidden > 0 && (
                <Text UNSAFE_className={classes.hint}>
                    + {hidden} more scene{hidden === 1 ? '' : 's'}
                </Text>
            )}
            <Text UNSAFE_className={classes.previewSummary}>
                {plan.length} trials · {swaps} model swap{swaps === 1 ? '' : 's'}
            </Text>
        </Flex>
    );
};
