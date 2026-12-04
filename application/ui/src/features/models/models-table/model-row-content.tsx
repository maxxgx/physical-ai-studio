import { ActionButton, Item, TabList, TabPanels, Tabs, Text, View } from '@geti-ui/ui';

import { SchemaModel } from '../../../api/openapi-spec';
import { MetricsContent } from '../metrics/metrics';
import { ModelDetails } from '../model-details/model-details';
import { ModelFormats } from '../model-formats/model-formats';

import classes from './model-row-content.module.css';

interface ModelRowContentProps {
    model: SchemaModel;
    /** Every model of the project, to name the parent. */
    models?: SchemaModel[];
    onSetParent?: () => void;
    onShowInLineage?: () => void;
}

/** "Fine-tuned from X" or "No parent recorded": a null parent proves neither a base model nor a deleted parent. */
const ParentLine = ({
    model,
    models,
    onSetParent,
    onShowInLineage,
}: {
    model: SchemaModel;
    models: SchemaModel[];
    onSetParent: () => void;
    onShowInLineage?: () => void;
}) => {
    const parent = models.find((candidate) => candidate.id === model.parent_model_id);
    const text = parent
        ? `Fine-tuned from ${parent.name}${(parent.version ?? 1) > 1 ? ` v${parent.version}` : ''}`
        : model.parent_model_id
          ? 'Parent in another project'
          : 'No parent recorded';
    return (
        <div className={classes.parentLine} data-testid='parent-line'>
            <Text>{text}</Text>
            <span aria-hidden>·</span>
            <ActionButton isQuiet onPress={onSetParent}>
                {model.parent_model_id ? 'Change parent' : 'Set parent'}
            </ActionButton>
            {onShowInLineage && (
                <ActionButton isQuiet onPress={onShowInLineage}>
                    Show in lineage
                </ActionButton>
            )}
        </div>
    );
};

export const ModelRowContent = ({ model, models = [], onSetParent, onShowInLineage }: ModelRowContentProps) => {
    return (
        <View UNSAFE_className={classes.modelRowContent}>
            {onSetParent && (
                <ParentLine model={model} models={models} onSetParent={onSetParent} onShowInLineage={onShowInLineage} />
            )}
            <Tabs>
                <TabList marginBottom={'size-200'}>
                    <Item key='model_formats'>Model formats</Item>
                    <Item key='metrics'>Model Metrics</Item>
                    {/*<Item key='datasets'>Training Datasets</Item>*/}
                    <Item key='training_details'>Training Details</Item>
                </TabList>
                <TabPanels>
                    <Item key='model_formats'>
                        <ModelFormats model={model} />
                    </Item>
                    <Item key='metrics'>
                        <MetricsContent modelId={model.id!} />
                    </Item>
                    {/*<Item key='datasets'>
                        <ComingSoon />
                    </Item>*/}
                    <Item key='training_details'>
                        <ModelDetails model={model} />
                    </Item>
                </TabPanels>
            </Tabs>
        </View>
    );
};
