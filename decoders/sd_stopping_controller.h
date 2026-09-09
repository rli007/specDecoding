/* Host/firmware draft stopping; no new neural-network operators.
 * Caller supplies the top-two logit gap after proposing each token. Supported
 * verification kernels have N = k + 1 for the enabled checkpoint bits k.
 * Numerical target verification and cache commit remain the caller's job.
 */
#ifndef SD_STOPPING_CONTROLLER_H
#define SD_STOPPING_CONTROLLER_H

#include <stdbool.h>
#include <stdint.h>

typedef struct {
    uint64_t checkpoints;
    unsigned limit;
    unsigned proposed;
    float gap_threshold;
    bool uncertain;
} sd_stopping_state;

static inline unsigned sd_guarded_budget(unsigned requested, unsigned prefix,
                                          unsigned remaining) {
    if (!prefix || remaining <= 1) return 0;
    unsigned slots = 128 - ((prefix - 1) % 128);
    unsigned safe = slots > 2 ? slots - 2 : 0;
    unsigned limit = requested < 32 ? requested : 32;
    if (limit > remaining - 1) limit = remaining - 1;
    return limit < safe ? limit : safe;
}

static inline sd_stopping_state sd_stopping_begin(uint64_t checkpoints,
                                                  unsigned guarded_budget,
                                                  float gap_threshold) {
    sd_stopping_state state = {checkpoints, 0, 0, gap_threshold, false};
    unsigned maximum = guarded_budget < 32 ? guarded_budget : 32;
    for (unsigned k = 1; k <= maximum; ++k)
        if (checkpoints & (UINT64_C(1) << k)) state.limit = k;
    return state;
}

/* Returns whether to generate another guess. Do not call when limit == 0:
 * the caller must perform ordinary target decoding in that case. */
static inline bool sd_stopping_observe(sd_stopping_state *state, float gap) {
    if (state->proposed >= state->limit) return false;
    ++state->proposed;
    state->uncertain = state->uncertain || gap < state->gap_threshold;
    bool checkpoint = (state->checkpoints & (UINT64_C(1) << state->proposed)) != 0;
    return state->proposed < state->limit && !(checkpoint && state->uncertain);
}

#endif
