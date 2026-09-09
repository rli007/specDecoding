#include "decoders/sd_stopping_controller.h"
unsigned check(unsigned requested, unsigned prefix, unsigned remaining,
               uint64_t mask, float threshold, const float *gaps, unsigned n) {
    unsigned guarded = sd_guarded_budget(requested, prefix, remaining);
    sd_stopping_state s = sd_stopping_begin(mask, guarded, threshold);
    for (unsigned i=0; i<n && s.limit; ++i)
        if (!sd_stopping_observe(&s, gaps[i])) break;
    return s.proposed;
}
unsigned guard(unsigned requested,unsigned prefix,unsigned remaining) {
    return sd_guarded_budget(requested,prefix,remaining);
}
