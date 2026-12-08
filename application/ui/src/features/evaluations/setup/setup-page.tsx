import { Breadcrumbs, Flex, Heading, Item, View } from '@geti-ui/ui';
import { useSearchParams } from 'react-router';

import { paths } from '../../../paths';
import { useProjectId } from '../../projects/use-project';
import { readModelIds } from '../urls';

/** ``/evaluations/new``: a new evaluation's setup. ``?models=`` preselects models in pick order. */
export const SetupPage = () => {
    const { project_id } = useProjectId();
    const [search] = useSearchParams();
    const modelIds = readModelIds(search);

    return (
        <View padding='size-300' maxWidth='size-6000' marginX='auto'>
            <Flex direction='column' gap='size-200'>
                <Breadcrumbs>
                    <Item key='evaluations' href={paths.project.evaluations.index({ project_id })}>
                        Evaluations
                    </Item>
                    <Item key='new'>New</Item>
                </Breadcrumbs>
                <Heading level={1} margin={0}>
                    New evaluation
                </Heading>
                <ul aria-label='Models'>
                    {modelIds.map((id) => (
                        <li key={id}>{id}</li>
                    ))}
                </ul>
            </Flex>
        </View>
    );
};
