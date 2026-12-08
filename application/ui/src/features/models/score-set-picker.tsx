import { Item, Picker, Text } from '@geti-ui/ui';

import { SchemaModelLineage } from '../../api/openapi-spec';
import { formatWhen } from '../evaluations/format';

/**
 * Where scores come from: one scene set, each model's latest evaluation on it. The same picker, in the same place,
 * on the List and the Lineage; the URL's ``?set=`` keeps it.
 */
export const ScoreSetPicker = ({
    lineage,
    onChange,
}: {
    lineage: SchemaModelLineage | undefined;
    onChange: (set: string) => void;
}) => {
    const sets = lineage?.scene_sets ?? [];
    return (
        <Picker
            label='Scores'
            labelPosition='side'
            width='size-4600'
            placeholder={lineage === undefined ? '' : 'No evaluations yet'}
            isDisabled={sets.length === 0}
            items={sets}
            selectedKey={lineage?.selected_scene_set ?? null}
            onSelectionChange={(key) => key !== null && onChange(String(key))}
        >
            {(set) => (
                <Item key={set.key} textValue={set.name}>
                    <Text>{set.name}</Text>
                    <Text slot='description'>
                        {[set.latest_at ? formatWhen(set.latest_at) : null, `${set.evaluations} evaluations`]
                            .filter(Boolean)
                            .join(' · ')}
                    </Text>
                </Item>
            )}
        </Picker>
    );
};
