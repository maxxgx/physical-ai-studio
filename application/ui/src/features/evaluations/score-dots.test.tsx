import { describe, expect, it } from '@rstest/core';
import { screen, within } from '@testing-library/react';

import { render } from '../../test-utils/render';
import { Score } from '../models/shared/score';
import { ScoreDots } from './score-dots';

const dots = (container: HTMLElement) =>
    [...within(container).getByTestId('score-dots').querySelectorAll('i')].map((dot) => dot.className);

describe('Score dots', () => {
    it('draw the same dots on the evaluation pages and in Models: one per trial, by result, hollow when not run', async () => {
        render(
            <>
                <div data-testid='results'>
                    <ScoreDots successes={2} n={3} planned={4} isFinished={false} />
                </div>
                <div data-testid='models'>
                    <Score
                        score={{
                            evaluation_id: 'e',
                            evaluation_at: null,
                            finished: false,
                            finished_early: false,
                            successes: 2,
                            n: 3,
                            planned: 4,
                            trained_on_set: false,
                        }}
                    />
                </div>
            </>
        );

        const results = dots(await screen.findByTestId('results'));
        expect(results).toEqual(dots(screen.getByTestId('models')));
        expect(results).toHaveLength(4);
        expect(results[0]).toMatch(/ok/);
        expect(results[1]).toMatch(/ok/);
        expect(results[2]).toMatch(/fail/);
        expect(results[3]).toBe('');
    });
});
