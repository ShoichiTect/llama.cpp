#pragma once

#include "ggml.h"
#include "ggml-cpp.h"

#include <cstdint>
#include <vector>

struct llama_context;
struct llama_model;

// inkling2_loop (S28): the activation bank of the loop core.
//
//   the looped core runs the same physical layers `n_passes` times. pass p > 0 needs four sets of
//   tensors of the token: the prelude output (its `cur`), the cross-depth blocks that the passes
//   below it accumulated (`blocks`), and the output of the pass below it (`bank_out`). all of them
//   are pure functions of the token and its causal past, so they can be stored once and fed back
//   into the graph as inputs - that is what makes a raise of the depth cheaper than re-running the
//   shallow passes: the deep pass alone is replayed over the interval.
//
//   layout of a bank: one row per position, `n_slot` bands of `n_embd` values:
//     slot 0                 the input of the last pass (= the prelude output)
//     slot 1 .. n_slot - 2   the cross-depth blocks of the pass below
//     slot n_slot - 1        the output of the pass below (= `bank_out`)
//
//   the write of a run at depth d stores what pass d would consume, so a raise d -> d + 1 reads it.
struct llama_bank {
    ggml_context_ptr        ctx;
    ggml_backend_buffer_ptr buf;

    // one tensor per slot, [n_embd, n_cap] each: a gather/scatter on a base tensor, not on a view with
    // an offset (the backend kernels take the offset from the tensor, but keeping it simple avoids it)
    std::vector<ggml_tensor *> data;

    uint32_t n_slot = 0;
    uint32_t n_embd = 0;
    uint32_t n_cap  = 0;
};

// create a bank for the positions [0, n_cap) of ctx's model, on the device the model outputs on
llama_bank * llama_bank_create(llama_context & ctx, uint32_t n_cap, ggml_type type);

// n_slot of the looped model of ctx: 1 (pass input) + blocks - 1 + 1 (pass output)
uint32_t llama_bank_slots(const llama_context & ctx);

void llama_bank_destroy(llama_bank * bank);
