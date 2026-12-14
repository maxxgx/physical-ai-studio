import { CSSProperties } from 'react';

import { clsx } from 'clsx';

import { LabelColor } from './labels';

import classes from './slot-swatch.module.css';

export const COLOR_HEX: Record<LabelColor, string> = {
    blue: '#4f8ff7',
    orange: '#e68619',
    purple: '#b07cf2',
    teal: '#20b2aa',
    red: '#e34850',
    green: '#26ab66',
    yellow: '#d9c441',
    gray: '#9098a6',
};

const DEFAULT_SLOT_HEX = ['#4f8ff7', '#b07cf2', '#ec6fb4', '#d9c441'] as const;

/** Resolve the concrete hex colour of a model slot (explicit custom colour first, else default slot palette). */
export const resolveSlotHex = (slot: number, color?: LabelColor | null): string =>
    color && color in COLOR_HEX ? COLOR_HEX[color] : DEFAULT_SLOT_HEX[Math.max(0, slot) % DEFAULT_SLOT_HEX.length];

/** Inline CSS custom property `--slot` when a custom model colour is picked. */
export const slotStyle = (slot: number, color?: LabelColor | null): CSSProperties =>
    ({ '--slot': resolveSlotHex(slot, color) }) as CSSProperties;

/** The colour class of a model's slot within one evaluation, for anything that wears it (a swatch, a queue item). */
export const slotClass = (slot: number) => classes[`slot${Math.max(0, slot) % 4}`];

/** A model's slot colour: its custom colour if chosen, otherwise its pick order in this evaluation. */
export const SlotSwatch = ({ slot, color }: { slot: number; color?: LabelColor | null }) => (
    <span
        className={clsx(classes.swatch, slotClass(slot))}
        style={color ? slotStyle(slot, color) : undefined}
        data-slot={slot}
        data-color={color ?? undefined}
        aria-hidden
    />
);
