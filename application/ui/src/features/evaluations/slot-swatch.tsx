import { clsx } from 'clsx';

import classes from './slot-swatch.module.css';

/** The colour class of a model's slot within one evaluation, for anything that wears it (a swatch, a queue item). */
export const slotClass = (slot: number) => classes[`slot${Math.max(0, slot) % 4}`];

/** A model's slot colour: its pick order in this evaluation. */
export const SlotSwatch = ({ slot }: { slot: number }) => (
    <span className={clsx(classes.swatch, slotClass(slot))} data-slot={slot} aria-hidden />
);
